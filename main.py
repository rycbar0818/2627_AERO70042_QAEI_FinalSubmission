"""
main.py - main script for QAEI coursework: Legacy airline, Airbus A321neo, London Heathrow <-> Boston, one round trip per day.

Usage
    python3 main.py path/to/data [--mc-samples N] [--outdir DIR]

Writes
    Results_Basic/      basic methods for all four sets (Tutorials 1-4)
    Results_Advanced/   advanced Set 1 (Poll-Schumann + BFFM2 + MEEM2, Monte Carlo);
                        Sets 2-4 as basic
Each folder: numerical.dat, Fuelburn.png, Ozone.png, PM.png, fuelburn_3d.nc.
numerical.dat has a [BAU] block, a [SAF] block and a [SAF minus BAU] cost-benefit block.
"""

import argparse
import datetime as dt
import os
import sys
import warnings

import numpy as np

import config as C
import emissions as EM
import composition as CO
import contrails as CT
import impact as IM
import plotting as PL
from cubed_sphere import load_grid

warnings.filterwarnings("ignore", category=RuntimeWarning)


# =============================================================================
# Sets 2-4 for one set of annual emissions and one fuel scenario
# =============================================================================
def saf_factors(blend):
    """Multipliers on BAU quantities for a SAF blend fraction (0 = jet fuel, 1 = all SAF)."""
    f = float(blend)
    nvpm = 1.0 - f * (1.0 - C.SAF_NVPM_FACTOR)
    return {"blend": f,
            "co2": 1.0 - f * (1.0 - C.SAF_CO2_FACTOR),
            "nox": 1.0 - f * (1.0 - C.SAF_NOX_FACTOR),
            "nvpm": nvpm,
            "sulphur": (1.0 - f) if C.SAF_SULPHUR_FREE else 1.0,
            "price": 1.0 + f * (C.SAF_PRICE_FACTOR - 1.0),
            "contrail": nvpm ** C.CONTRAIL_ICE_GAMMA}


def assess(em, scenario, shared, blend=None):
    """em: annual cruise fuel/NOx/nvPM (kg, particles). scenario: 'BAU' or 'SAF'.

    blend: SAF fraction of the fuel for the SAF scenario (default C.SAF_BLEND).
    """
    saf = scenario == "SAF"
    fx = saf_factors((C.SAF_BLEND if blend is None else blend) if saf else 0.0)
    fuel = em["fuel_kg"]
    co2 = C.EI_CO2 * fuel * fx["co2"]
    nox = em["nox_kg"] * fx["nox"]
    nvpm_n = em["nvpm_n"] * fx["nvpm"]
    nvpm_kg = em["nvpm_kg"] * fx["nvpm"]
    # SO2 (T1 p.8): 98 % of fuel sulphur -> SO2 (x 64/32); SAF is sulphur-free
    sox = 0.98 * C.FUEL_SULPHUR_PPM * 1e-6 * fuel * 2 * fx["sulphur"]

    comp = CO.composition_response(shared["gc_case"], shared["gc_base"], nox, shared["pop"])      # Set 2
    ef_scale = fx["contrail"]
    con = CT.contrail_summary(shared["data_dir"], ef_scale)                                       # Set 3
    clim = IM.aggregate_co2e(co2, nox, con["annual_ef_J"])                                        # Set 4
    o3_deaths = IM.o3_to_morts(comp["o3_exposure_ppbv"])
    pm_deaths = IM.pm25_to_morts(comp["pm_exposure_ugm3"])
    val = IM.monetize_impacts(clim, o3_deaths, pm_deaths)
    fuel_cost = fuel * C.JET_FUEL_PRICE_USD_PER_KG * fx["price"]
    return {"scenario": scenario, "fuel_kg": fuel, "co2_kg": co2, "nox_kg": nox, "nvpm_n": nvpm_n,
            "nvpm_kg": nvpm_kg, "sox_kg": sox, "comp": comp, "contrail": con, "clim": clim,
            "o3_deaths": o3_deaths, "pm_deaths": pm_deaths, "val": val,
            "fuel_cost_usd": fuel_cost, "contrail_ef_scale": ef_scale, "blend": fx["blend"]}


# =============================================================================
# Writing numerical.dat
# =============================================================================
def _line(label, value, unit, fmt="{:.4e}"):
    return f"{label:<60s} {fmt.format(value):>14s}  {unit}"


def scenario_block(r, ask):
    v, cl, cm, cn = r["val"], r["clim"], r["comp"], r["contrail"]
    return [
        f"[{r['scenario']}]",
        "# Set 1 - emissions (cruise only, one year)",
        _line("Fuel burn", r["fuel_kg"], "kg fuel"),
        _line("CO2 emissions", r["co2_kg"], "kg CO2"),
        _line("NOx emissions (NO2 mass basis)", r["nox_kg"], "kg NOx"),
        _line("nvPM number emissions", r["nvpm_n"], "particles"),
        _line("nvPM mass emissions", r["nvpm_kg"], "kg"),
        _line("SO2 emissions", r["sox_kg"], "kg SO2"),
        "# Set 2 - composition",
        _line("NOx scale factor k (airline NOx / 28.1 Gg)", cm["scale_factor"], "-"),
        _line("Total change in global ozone", cm["d_o3_global_tg"], "Tg O3"),
        _line("Mean change in ozone column", cm["d_col_mean_du"] * 1e3, "mDU"),
        _line("Population-weighted change in surface ozone", cm["o3_exposure_ppbv"], "ppbv"),
        _line("Population-weighted change in surface PM2.5", cm["pm_exposure_ugm3"] * 1e3, "ng m-3"),
        _line("Area-weighted change in surface ozone", cm["d_o3_sfc_areamean_pptv"], "pptv"),
        _line("Area-weighted change in surface PM2.5", cm["d_pm_sfc_areamean_ngm3"], "ng m-3"),
        "# Set 3 - contrails",
        _line("Annual contrail energy forcing", cn["annual_ef_J"], "J"),
        _line("Mean contrail energy forcing per flight", cn["mean_ef_per_flight_J"], "J"),
        _line("Mean contrail energy forcing per km flown", cn["mean_ef_per_km_J"], "J km-1"),
        _line("Flights producing a net warming contrail", 100 * cn["frac_warming"], "%", "{:.2f}"),
        _line("Flights producing a net cooling contrail", 100 * cn["frac_cooling"], "%", "{:.2f}"),
        _line("Flights producing no contrail forcing", 100 * cn["frac_none"], "%", "{:.2f}"),
        "# Set 4 - climate and health",
        _line("Climate impact of CO2", cl["co2_tco2e"], "t CO2-eq"),
        _line("Climate impact of NOx (GWP100 = 34.7)", cl["nox_tco2e"], "t CO2-eq"),
        _line("Climate impact of NOx and CO2", cl["co2_nox_tco2e"], "t CO2-eq"),
        _line("Climate impact of contrails (GWP100, ERF/RF = 0.42)", cl["contrail_tco2e"], "t CO2-eq"),
        _line("Ozone mortalities worldwide", r["o3_deaths"], "deaths per year"),
        _line("PM2.5 mortalities worldwide", r["pm_deaths"], "deaths per year"),
        f"# Set 4 - valuation ({C.CURRENCY}; SCC {C.SCC_USD_PER_TCO2:.0f} USD/t, VSL {IM.calc_us_vsl()/1e6:.2f} M USD)",
        _line("Monetary value: climate - CO2", v["usd_co2"], "USD"),
        _line("Monetary value: climate - NOx", v["usd_nox"], "USD"),
        _line("Monetary value: climate - contrails", v["usd_contrail"], "USD"),
        _line("Monetary value: air quality - ozone", v["usd_ozone"], "USD"),
        _line("Monetary value: air quality - PM2.5", v["usd_pm"], "USD"),
        _line("Monetary value: climate subtotal", v["usd_climate"], "USD"),
        _line("Monetary value: air quality subtotal", v["usd_air_quality"], "USD"),
        _line("Monetary value: TOTAL environmental impact", v["usd_total"], "USD"),
        _line("Environmental cost per available seat-km", v["usd_total"] / ask, "USD per ASK"),
        _line("Share of environmental cost from climate", 100 * v["usd_climate"] / v["usd_total"], "%", "{:.1f}"),
        _line("Fuel cost (cruise fuel, for reference)", r["fuel_cost_usd"], "USD"),
        "",
    ]


def saf_block(bau, saf):
    L = ["[SAF minus BAU]", "# negative change = SAF reduces that damage"]
    for k, name in [("usd_co2", "CO2"), ("usd_nox", "NOx"), ("usd_contrail", "contrails"),
                    ("usd_ozone", "ozone"), ("usd_pm", "PM2.5"), ("usd_total", "TOTAL")]:
        L.append(_line(f"Change in damage: {name}", saf["val"][k] - bau["val"][k], "USD"))
    avoided = bau["val"]["usd_total"] - saf["val"]["usd_total"]
    extra = saf["fuel_cost_usd"] - bau["fuel_cost_usd"]
    L += [_line("Contrail EF scaling applied for SAF", saf["contrail_ef_scale"], "-", "{:.3f}"),
          _line("Avoided environmental damage with SAF", avoided, "USD"),
          _line("Extra fuel cost of SAF", extra, "USD"),
          _line("Net benefit of SAF (avoided damage - extra cost)", avoided - extra, "USD"),
          _line("Benefit-cost ratio of SAF", avoided / extra, "-", "{:.4f}"),
          "# discount-rate sensitivity (EPA 2023 SC-CO2 at 2.5 / 2.0 / 1.5 %)"]
    d_t = bau["clim"]["total_tco2e"] - saf["clim"]["total_tco2e"]
    d_aq = bau["val"]["usd_air_quality"] - saf["val"]["usd_air_quality"]
    for rate, scc in C.SCC_SENSITIVITY.items():
        L.append(_line(f"Net benefit of SAF, SCC {scc:.0f} USD/t ({rate})", d_t * scc + d_aq - extra, "USD"))
    return L + [""]


def blend_block(em, bau, shared):
    """SAF blend sweep: cost-benefit for each blend fraction in C.SAF_BLEND_SWEEP."""
    L = ["[SAF blend sweep]",
         "# each SAF effect scaled linearly with the blend fraction (contrails by the power law)",
         f"# {'blend':>6s} {'avoided USD':>12s} {'extra fuel USD':>14s} {'net USD':>12s} {'BCR':>7s}"
         f" {'deaths avoided':>14s} {'climate tCO2e':>14s}"]
    for f in C.SAF_BLEND_SWEEP:
        r = assess(em, "SAF", shared, blend=f)
        avoided = bau["val"]["usd_total"] - r["val"]["usd_total"]
        extra = r["fuel_cost_usd"] - bau["fuel_cost_usd"]
        deaths = (bau["o3_deaths"] + bau["pm_deaths"]) - (r["o3_deaths"] + r["pm_deaths"])
        d_clim = r["clim"]["total_tco2e"] - bau["clim"]["total_tco2e"]
        L.append(f"  {f:>6.0%} {avoided:>12.4e} {extra:>14.4e} {avoided - extra:>12.4e} {avoided / extra:>7.4f}"
                 f" {deaths:>14.4f} {d_clim:>+14.1f}")
    return L + [""]


def regulatory_block(em, bau, shared):
    """Emissions and costs if the UK SAF Mandate's minimum is applied (LHR uplift only)."""
    L = ["[Regulatory minimum SAF: UK SAF Mandate]",
         f"# blend applied to fuel uplifted at LHR only ({C.SAF_UK_UPLIFT_SHARE:.0%} of the airline's fuel)",
         "# 'change' columns are scenario minus BAU"]
    for year, obligation in C.SAF_UK_MANDATE.items():
        f = obligation * C.SAF_UK_UPLIFT_SHARE
        r = assess(em, "SAF", shared, blend=f)
        avoided = bau["val"]["usd_total"] - r["val"]["usd_total"]
        extra = r["fuel_cost_usd"] - bau["fuel_cost_usd"]
        deaths = (r["o3_deaths"] + r["pm_deaths"]) - (bau["o3_deaths"] + bau["pm_deaths"])
        L += [f"# {year}: {obligation:.0%} obligation -> {f:.1%} of the airline's annual fuel is SAF",
              _line(f"{year} CO2 emissions (change)", r["co2_kg"] - bau["co2_kg"], "kg CO2"),
              _line(f"{year} NOx emissions (change)", r["nox_kg"] - bau["nox_kg"], "kg NOx"),
              _line(f"{year} nvPM number emissions (change)", r["nvpm_n"] - bau["nvpm_n"], "particles"),
              _line(f"{year} SO2 emissions (change)", r["sox_kg"] - bau["sox_kg"], "kg SO2"),
              _line(f"{year} Deaths (change)", deaths, "deaths per year", "{:.4f}"),
              _line(f"{year} Climate impact incl. contrails (change)",
                    r["clim"]["total_tco2e"] - bau["clim"]["total_tco2e"], "t CO2-eq", "{:+.1f}"),
              _line(f"{year} Avoided environmental damage", avoided, "USD"),
              _line(f"{year} Extra fuel cost", extra, "USD"),
              _line(f"{year} Net benefit", avoided - extra, "USD"),
              _line(f"{year} Benefit-cost ratio", avoided / extra, "-", "{:.4f}")]
    return L + [""]


def header(method, shared):
    gc = shared["gc_info"]
    L = ["# QAEI 2026 coursework - Legacy airline: A321neo (2 x PW1100G), LHR <-> BOS",
         f"# Method: {method}",
         f"# One round trip per day = {C.FLIGHTS_PER_YEAR:g} flights per year; load factor {C.LOAD_FACTOR:.0%}",
         f"# Generated {dt.datetime.now():%Y-%m-%d %H:%M} by main.py",
         f"# GEOS-Chem: case = {gc['case']}, baseline = {gc['baseline']} [{gc['mode']}]",
         f"# Grid: {shared['grid_note']}",
         f"# Population: {shared['pop_note']}",
         f"# SAF scenario: {C.SAF_BLEND:.0%} SAF blend (1 = full switch, as in the spec)"]
    if gc["mode"] != "real":
        L += ["# NOTE: no file named 'baseline' was supplied; eur_data_v2.npz is used as the baseline",
              "#       because it reproduces the Tutorial 2 worked example exactly (see README)."]
    if shared["pop_note"].startswith("STAND-IN"):
        L += ["# NOTE: population weighting uses a stand-in (city populations); replace",
              "#       GC_Output/Population_2015_c48.nc with the real file for final numbers."]
    return L + [""]


def write_outputs(outdir, method, em, results, shared, extra_lines=()):
    os.makedirs(outdir, exist_ok=True)
    # available seat-km: seats x one-way distance x flights per year
    ask = C.SEATS * shared["distance_km"] * C.FLIGHTS_PER_YEAR
    lines = header(method, shared)
    for r in results:
        lines += scenario_block(r, ask)
    lines += saf_block(results[0], results[1]) + list(extra_lines)
    with open(os.path.join(outdir, "numerical.dat"), "w") as f:
        f.write("\n".join(lines) + "\n")

    fuel3d, lon_e, lat_e, z_e = EM.grid_fuel(em["segments"])
    EM.save_fuel_grid(os.path.join(outdir, "fuelburn_3d.nc"), fuel3d, lon_e, lat_e, z_e,
                      f"Annual cruise fuel burn, {method}")
    short = method.split(" ")[0].lower()
    PL.plot_fuelburn(fuel3d, lon_e, lat_e, os.path.join(outdir, "Fuelburn.png"),
                     f"Annual cruise fuel burn, LHR–BOS ({short})")
    bau = results[0]
    PL.plot_ozone(shared["grid"], bau["comp"]["d_o3_sfc_pptv"], os.path.join(outdir, "Ozone.png"),
                  f"Surface ozone, BAU ({short})")
    PL.plot_pm(shared["grid"], bau["comp"]["d_pm_sfc_ngm3"], os.path.join(outdir, "PM.png"),
               f"Surface PM$_{{2.5}}$, BAU ({short})")


# =============================================================================
# Advanced-method extras
# =============================================================================
def monte_carlo_block(mc, shared):
    """Push each Monte Carlo emissions sample through Sets 2-4; report 5 / 50 / 95 %."""
    import pandas as pd
    rows = []
    for _, s in mc.iterrows():
        em = {k: s[k] for k in ("fuel_kg", "nox_kg", "nvpm_n", "nvpm_kg")}
        b, f = assess(em, "BAU", shared), assess(em, "SAF", shared)
        rows.append({
            "Fuel burn (kg)": b["fuel_kg"], "CO2 (kg)": b["co2_kg"], "NOx (kg)": b["nox_kg"],
            "nvPM number": b["nvpm_n"], "Global ozone change (Tg)": b["comp"]["d_o3_global_tg"],
            "Ozone deaths": b["o3_deaths"], "PM2.5 deaths": b["pm_deaths"],
            "CO2+NOx climate (tCO2-eq)": b["clim"]["co2_nox_tco2e"],
            "Total damage BAU (USD)": b["val"]["usd_total"],
            "SAF net benefit (USD)": (b["val"]["usd_total"] - f["val"]["usd_total"])
            - (f["fuel_cost_usd"] - b["fuel_cost_usd"])})
    df = pd.DataFrame(rows)
    L = ["[Monte Carlo uncertainty, advanced method]",
         f"# {len(mc)} samples: load factor, cruise level, Mach, wind, Poll-Schumann/BFFM2/nvPM errors",
         f"# {'quantity':<40s} {'5th pct':>12s} {'median':>12s} {'95th pct':>12s}"]
    for col in df.columns:
        q = np.percentile(df[col], [5, 50, 95])
        L.append(f"{col:<42s} {q[0]:>12.4e} {q[1]:>12.4e} {q[2]:>12.4e}")
    return L + [""], df


def comparison_lines(basic, adv):
    pairs = [("Fuel burn", lambda r: r["fuel_kg"]), ("NOx", lambda r: r["nox_kg"]),
             ("nvPM number", lambda r: r["nvpm_n"]),
             ("Global ozone change", lambda r: r["comp"]["d_o3_global_tg"]),
             ("Ozone deaths", lambda r: r["o3_deaths"]), ("PM2.5 deaths", lambda r: r["pm_deaths"]),
             ("CO2+NOx climate", lambda r: r["clim"]["co2_nox_tco2e"]),
             ("Total damage (USD)", lambda r: r["val"]["usd_total"])]
    L = ["[Advanced vs basic, BAU]", f"# {'quantity':<30s} {'basic':>12s} {'advanced':>12s} {'diff %':>8s}"]
    for name, fn in pairs:
        b, a = fn(basic), fn(adv)
        L.append(f"{name:<32s} {b:>12.4e} {a:>12.4e} {100 * (a - b) / b:>8.2f}")
    return L + [""]


# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="directory containing GC_Output/ and QAEI_Contrails/")
    ap.add_argument("--mc-samples", type=int, default=C.MC_SAMPLES, help="Monte Carlo samples (0 = skip)")
    ap.add_argument("--outdir", default=".", help="where Results_Basic/ and Results_Advanced/ go")
    ap.add_argument("--saf-blend", type=float, default=C.SAF_BLEND,
                    help="SAF fraction of the fuel in the SAF scenario, 0-1 (default 1 = full switch)")
    args = ap.parse_args(argv)
    if not 0.0 < args.saf_blend <= 1.0:
        ap.error("--saf-blend must be in (0, 1]")
    C.SAF_BLEND = args.saf_blend
    data_dir = os.path.abspath(args.data_dir)
    print(f"Reading inputs from {data_dir}")

    # ---- inputs shared by every run ---------------------------------------
    gc_case, gc_base, gc_info = CO.load_gc_pair(data_dir)
    print(f"  GEOS-Chem: {gc_info['case']} minus {gc_info['baseline']} [{gc_info['mode']}]")
    grid, grid_note = load_grid(os.path.join(data_dir, "GC_Output"), gc_case["cs_area"])
    print(f"  {grid_note}")
    pop, pop_note = IM.load_population(data_dir, grid)
    print(f"  {pop_note}")
    distance_km = EM.great_circle_distance_km(C.ORIGIN["lat"], C.ORIGIN["lon"],
                                              C.DESTINATION["lat"], C.DESTINATION["lon"])
    shared = {"data_dir": data_dir, "gc_case": gc_case, "gc_base": gc_base, "gc_info": gc_info,
              "grid": grid, "grid_note": grid_note, "pop": pop, "pop_note": pop_note,
              "distance_km": distance_km}

    # ---- 1. BASIC -----------------------------------------------------------
    print("Basic method (Tutorials 1-4)")
    em_b = EM.basic_annual()
    res_b = [assess(em_b, "BAU", shared), assess(em_b, "SAF", shared)]
    pf = em_b["per_flight"]["out"]
    lto_fuel, lto_nox = EM.calc_LTO(C.ICAO_EI_NOX, C.ICAO_FUEL_FLOW)
    extra_b = ["[Basic method details, per one-way flight]",
               _line("Great-circle distance", pf["distance_km"], "km", "{:.1f}"),
               _line("Cruise true airspeed", pf["tas_ms"], "m s-1", "{:.1f}"),
               _line("Cruise time", pf["time_h"], "h", "{:.3f}"),
               _line("Mass at end of cruise (OEW + payload + reserve)", pf["mass_end_kg"], "kg", "{:.0f}"),
               _line("Cruise fuel burn (Breguet)", pf["fuel_kg"], "kg", "{:.1f}"),
               _line("Mean cruise fuel flow per engine", pf["ff_per_engine"], "kg s-1", "{:.4f}"),
               _line("Cruise EI NOx (BFFM2)", pf["ei_nox"], "g kg-1", "{:.3f}"),
               _line("Cruise EI nvPM mass (BFFM2-style)", pf["ei_nvpm_m"], "mg kg-1", "{:.3f}"),
               _line("Cruise EI nvPM number (BFFM2-style)", pf["ei_nvpm_n"], "kg-1"),
               _line("NOx per flight", pf["nox_kg"], "kg", "{:.1f}"),
               "# LTO cycle for reference only (not in the totals above, which are cruise only)",
               _line("LTO fuel per flight (ICAO times)", lto_fuel, "kg", "{:.1f}"),
               _line("LTO NOx per flight", lto_nox / 1e3, "kg", "{:.2f}"),
               ""] + blend_block(em_b, res_b[0], shared) + regulatory_block(em_b, res_b[0], shared)
    out_b = os.path.join(args.outdir, "Results_Basic")
    write_outputs(out_b, "BASIC (all four sets)", em_b, res_b, shared, extra_b)
    print(f"  wrote {out_b}")

    # ---- 2. ADVANCED --------------------------------------------------------
    print("Advanced method (Set 1): Poll-Schumann + BFFM2 + MEEM2")
    em_a = EM.advanced_annual()
    res_a = [assess(em_a, "BAU", shared), assess(em_a, "SAF", shared)]
    extra_a = ["[Advanced method details, per one-way flight]"]
    for d, name in (("out", "LHR->BOS"), ("back", "BOS->LHR")):
        p = em_a["per_flight"][d]
        extra_a += [_line(f"{name}: take-off mass (Poll-Schumann)", p["takeoff_mass_kg"], "kg", "{:.0f}"),
                    _line(f"{name}: flight time", p["time_h"], "h", "{:.3f}"),
                    _line(f"{name}: cruise fuel burn", p["fuel_kg"], "kg", "{:.1f}"),
                    _line(f"{name}: whole-flight fuel burn", p["fuel_full_kg"], "kg", "{:.1f}"),
                    _line(f"{name}: mean cruise fuel flow per engine", p["cruise_ff_per_engine"], "kg s-1", "{:.4f}"),
                    _line(f"{name}: cruise EI NOx (BFFM2)", p["cruise_ei_nox"], "g kg-1", "{:.3f}"),
                    _line(f"{name}: cruise EI nvPM number (MEEM2)", p["cruise_ei_nvpm_n"], "kg-1")]
    ff = em_a["full_flight"]
    extra_a += [_line("Whole-flight annual fuel (incl. climb and descent)", ff["fuel_kg"], "kg"),
                _line("Whole-flight annual NOx", ff["nox_kg"], "kg"),
                _line("Whole-flight annual nvPM number", ff["nvpm_n"], "particles"), ""]
    extra_a += comparison_lines(res_b[0], res_a[0])
    mc_df = None
    if args.mc_samples > 0:
        mc = EM.advanced_monte_carlo(args.mc_samples)
        mc_lines, mc_df = monte_carlo_block(mc, shared)
        extra_a += mc_lines
    out_a = os.path.join(args.outdir, "Results_Advanced")
    write_outputs(out_a, "ADVANCED (Set 1: Poll-Schumann, BFFM2, MEEM2; Sets 2-4 basic)",
                  em_a, res_a, shared, extra_a)
    if mc_df is not None:
        mc_df.to_csv(os.path.join(out_a, "monte_carlo.csv"), index=False)
    print(f"  wrote {out_a}")
    return 0


if __name__ == "__main__":
    sys.exit(main())