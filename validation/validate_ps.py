"""
validate_ps.py - checks the advanced Set 1 method (Poll-Schumann) against REAL A321neo data. 
MUST separate from main.py, so nothing in the main code is changed.

Usage (from the qaei folder):
    python3 validation/validate_ps.py --prc2025 ~/fyp/prc2025data/download \
                                      --prc2024 ~/fyp/prc2024data/flights

Two checks
----------
1. FUEL (PRC 2025 data challenge, ACARS fuel telemetry + ADS-B tracks)
   Every A321neo flight on a long route (> 3,000 km) with measured fuel: 
   Almaty <-> Heathrow (5,624 km) and Singapore <-> Shanghai (3,806 km). 
     a. take the real ADS-B track (position, altitude, ground speed),
     b. run the same Poll-Schumann model as the advanced method along it,
     c. integrate the predicted fuel flow over each measured fuel interval,
     d. compare predicted with measured fuel, interval by interval.
2. TAKE-OFF MASS (PRC 2024 data challenge, airline-reported take-off weights)
   A321neo Manchester <-> New York JFK (5,362 km, 2022): 
   Use advanced method's trajectory on that route and compare Poll-Schumann's take-off mass with the real distribution, and also compare flight times.

Main limitation: there is no weather data (NTB: should not extend to weather reanalysis like FYP) so true airspeed is not known. 
** Assume Mach 0.78 for level cruise above FL250; elsewhere true airspeed = ground speed. 
"""

import argparse
import io
import os
import sys
import warnings
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # the qaei folder, for config/emissions
import config as C                                  # noqa: E402
import emissions as EM                              # noqa: E402

warnings.filterwarnings("ignore")
FT, KT, FPM = 0.3048, 0.514444, 0.3048 / 60
LONG_ROUTES = {"UAAA", "EGLL", "WSSS", "ZSPD"}      # airports of the long A321neo routes


# =============================================================================
# 1. FUEL CHECK (PRC 2025)
# =============================================================================
def load_prc2025_flights(d):
    """All A321neo flights between the long-route airports, with their fuel intervals."""
    out = []
    for phase in ("train", "rank", "final"):
        fl = pd.read_parquet(os.path.join(d, f"flightlist_{phase}.parquet"))
        fu = pd.read_parquet(os.path.join(d, f"fuel_{phase}.parquet"))
        sel = fl[(fl.aircraft_type == "A21N") & fl.origin_icao.isin(LONG_ROUTES)
                 & fl.destination_icao.isin(LONG_ROUTES)].copy()
        sel["phase"] = phase
        sel = sel.merge(fu.groupby("flight_id").size().rename("n_intervals"), left_on="flight_id",
                        right_index=True)
        out.append((phase, sel, fu[fu.flight_id.isin(sel.flight_id)]))
    return out


def read_track(zf, phase, fid):
    t = pd.read_parquet(io.BytesIO(zf.read(f"flights_{phase}/{fid}.parquet")))
    return t.sort_values("timestamp").drop_duplicates("timestamp")


def prepare_track(t, takeoff, landed, tas_mode="mach_cruise", dt_s=10):
    """Clean the ADS-B track and resample it to one point every dt_s seconds.

    Gaps are filled by straight-line interpolation. Altitude ft -> m, speed kt -> m/s.
    tas_mode 'mach_cruise': TAS = Mach 0.78 in level flight above FL250, else ground speed.
    tas_mode 'groundspeed': TAS = ground speed everywhere.
    """
    t = t.dropna(subset=["latitude", "longitude", "altitude"]).copy()
    t = t[(t.timestamp >= takeoff) & (t.timestamp <= landed)]
    if len(t) < 50:
        return None, 0.0
    t = t.set_index("timestamp")[["latitude", "longitude", "altitude", "groundspeed", "vertical_rate"]]
    grid = pd.date_range(takeoff.ceil("10s"), landed.floor("10s"), freq=f"{dt_s}s")
    r = t.reindex(t.index.union(grid)).interpolate(method="time", limit_direction="both").reindex(grid)
    # share of the airborne time actually covered by ADS-B points (gaps < 2 min count as covered)
    gaps = np.diff(t.index.values).astype("timedelta64[s]").astype(float)
    covered = (gaps[gaps <= 120].sum()) / max((landed - takeoff).total_seconds(), 1)
    r["altitude_m"] = (r.altitude * FT).clip(lower=10)
    T, p, a = EM.isa(r.altitude_m.to_numpy())
    gs = (r.groundspeed.fillna(r.groundspeed.median()) * KT).clip(lower=60).to_numpy()
    level = (r.altitude > 25000) & (r.vertical_rate.fillna(0).abs() < 300)
    tas = np.where(level, C.CRUISE_MACH * a, gs) if tas_mode == "mach_cruise" else gs
    r["T"], r["tas"], r["level"] = T, tas, level
    r.attrs["raw_times"] = t.index.values            # real ADS-B timestamps, for interval coverage
    return r, covered


def interval_coverage(raw_times, starts, ends, max_gap_s=60):
    """Share of each interval covered by real ADS-B points (gaps up to max_gap_s count as covered)."""
    tt = raw_times.astype("datetime64[ns]").astype("int64") / 1e9
    out = []
    for s, e in zip(pd.to_datetime(starts), pd.to_datetime(ends)):
        s9, e9 = s.value / 1e9, e.value / 1e9
        pts = np.concatenate([[s9], tt[(tt > s9) & (tt < e9)], [e9]])
        g = np.diff(pts)
        out.append(g[g <= max_gap_s].sum() / max(e9 - s9, 1))
    return np.array(out)


def run_ps(r, load_factor=C.LOAD_FACTOR, fid="x"):
    from pycontrails import Flight
    from pycontrails.models.ps_model import PSFlight
    fl = Flight(longitude=r.longitude.to_numpy(), latitude=r.latitude.to_numpy(),
                altitude=r.altitude_m.to_numpy(), time=r.index.to_numpy(),
                aircraft_type=C.AIRCRAFT_TYPE, flight_id=fid,
                passenger_load_factor=load_factor, cargo_load_factor=load_factor)
    fl["air_temperature"] = r["T"].to_numpy()
    fl["true_airspeed"] = r["tas"].to_numpy()
    out = PSFlight().eval(fl).dataframe
    return out


def interval_fuel(ps, starts, ends):
    """Integrate Poll-Schumann fuel flow over each [start, end] interval (kg)."""
    t = (ps["time"] - ps["time"].iloc[0]).dt.total_seconds().to_numpy()
    ff = ps["fuel_flow"].to_numpy()
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (ff[1:] + ff[:-1]) * np.diff(t))])
    t0 = ps["time"].iloc[0]
    s = (pd.to_datetime(starts) - t0).dt.total_seconds().to_numpy()
    e = (pd.to_datetime(ends) - t0).dt.total_seconds().to_numpy()
    return np.interp(e, t, cum) - np.interp(s, t, cum)


def fuel_check(d2025, tas_mode, load_factor=C.LOAD_FACTOR):
    rows, flights = [], []
    for phase, fl, fu in load_prc2025_flights(d2025):
        zf = zipfile.ZipFile(os.path.join(d2025, f"flights_{phase}.zip"))
        for _, f in fl.iterrows():
            r, cov = prepare_track(read_track(zf, phase, f.flight_id), f.takeoff, f.landed, tas_mode)
            if r is None:
                continue
            ps = run_ps(r, load_factor, f.flight_id)
            seg = fu[fu.flight_id == f.flight_id].copy()
            seg = seg[(seg.start >= f.takeoff) & (seg.end <= f.landed)]
            seg["pred_kg"] = interval_fuel(ps, seg.start, seg.end)
            # was the interval in level cruise? (majority of its points)
            lv = r["level"]
            seg["cruise"] = [lv[(lv.index >= s) & (lv.index <= e)].mean() > 0.8 for s, e in zip(seg.start, seg.end)]
            seg["route"] = f.origin_icao + "-" + f.destination_icao
            seg["phase"] = phase
            seg["coverage"] = interval_coverage(r.attrs["raw_times"], seg.start, seg.end)
            seg["minutes"] = (seg.end - seg.start).dt.total_seconds() / 60
            rows.append(seg)
            flights.append({"flight_id": f.flight_id, "route": f.origin_icao + "-" + f.destination_icao,
                            "phase": phase, "coverage": cov, "takeoff_mass_ps": float(ps.aircraft_mass.iloc[0]),
                            "measured_kg": seg.fuel_kg.sum(), "predicted_kg": seg.pred_kg.sum()})
    return pd.concat(rows), pd.DataFrame(flights)


def error_stats(seg, label):
    e = seg.pred_kg - seg.fuel_kg
    ratio = seg.pred_kg.sum() / seg.fuel_kg.sum()
    pct = 100 * e / seg.fuel_kg
    return {"subset": label, "intervals": len(seg), "flights": seg.flight_id.nunique(),
            "measured_kg": seg.fuel_kg.sum(), "predicted_kg": seg.pred_kg.sum(),
            "bias_%": 100 * (ratio - 1), "rmse_kg": float(np.sqrt((e ** 2).mean())),
            "median_abs_%": float(pct.abs().median()), "sd_%": float(pct.std())}


# =============================================================================
# 2. TAKE-OFF MASS AND FLIGHT-TIME CHECK (PRC 2024, Manchester <-> JFK)
# =============================================================================
def tow_check(d2024):
    fl = pd.concat([pd.read_csv(os.path.join(d2024, f)) for f in ("challenge_set.csv", "final_submission_set.csv")])
    obs = fl[(fl.aircraft_type == "A21N") & (((fl.adep == "EGCC") & (fl.ades == "KJFK"))
                                             | ((fl.adep == "KJFK") & (fl.ades == "EGCC")))].copy()
    # Fly the advanced method's trajectory on Manchester <-> JFK (temporarily change the route)
    orig, dest = C.ORIGIN, C.DESTINATION
    C.ORIGIN = {"code": "MAN", "lat": 53.3537, "lon": -2.2750}
    C.DESTINATION = {"code": "JFK", "lat": 40.6398, "lon": -73.7789}
    try:
        rows = []
        for lf in (0.7, 0.8, 0.9):
            res = EM.advanced_annual(load_factor=lf, keep_segments=False)
            for dname, (a, b) in (("out", ("EGCC", "KJFK")), ("back", ("KJFK", "EGCC"))):
                p = res["per_flight"][dname]
                o = obs[(obs.adep == a) & (obs.ades == b)]
                rows.append({"direction": f"{a}->{b}", "load_factor": lf,
                             "model_tow_kg": p["takeoff_mass_kg"], "model_time_min": p["time_h"] * 60,
                             "real_tow_median_kg": o.tow.median(), "real_tow_p10_kg": o.tow.quantile(.1),
                             "real_tow_p90_kg": o.tow.quantile(.9), "real_time_median_min": o.flight_duration.median(),
                             "real_flights": len(o), "real_with_tow": o.tow.notna().sum()})
    finally:
        C.ORIGIN, C.DESTINATION = orig, dest
    return pd.DataFrame(rows), obs


# =============================================================================
# Plots and report
# =============================================================================
def make_plots(seg, obs, tow, outdir):
    """Two-panel validation figure, drawn at the size it is printed in the report
    (about 13 cm wide) so the text reads at about 9 pt on the page."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5})
    names = {"EGCC": "MAN", "KJFK": "JFK"}
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 1.95))
    ax = axs[0]
    for route, mk in zip(sorted(seg.route.unique()), "osD^"):
        s = seg[seg.route == route]
        ax.scatter(s.fuel_kg / (s.minutes * 60), s.pred_kg / (s.minutes * 60), s=9, marker=mk, alpha=0.7,
                   label=route, linewidths=0)
    lim = [0, max(1.2, float((seg.fuel_kg / (seg.minutes * 60)).quantile(.99)) * 1.1)]
    ax.plot(lim, lim, color="0.4", lw=0.8)
    ax.plot(lim, [x * 1.1 for x in lim], color="0.7", lw=0.7, ls="--")
    ax.plot(lim, [x * 0.9 for x in lim], color="0.7", lw=0.7, ls="--")
    ax.set(xlim=lim, ylim=lim, xlabel="Measured fuel flow (kg/s)", ylabel="Model fuel flow (kg/s)",
           )
    ax.text(0.97, 0.04, "(a)", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    ax.legend(loc="upper left", handletextpad=0.2, borderpad=0.3, labelspacing=0.25, frameon=False)
    ax = axs[1]
    for i, (dname, g) in enumerate(obs.groupby(["adep", "ades"])):
        ax.hist(g.tow.dropna() / 1e3, bins=20, alpha=0.5, color=f"C{i}",
                label=f"real {names[dname[0]]}→{names[dname[1]]}")
    for _, r in tow[tow.load_factor == C.LOAD_FACTOR].iterrows():
        a, b = r.direction.split("->")
        ax.axvline(r.model_tow_kg / 1e3, ls="--", lw=1.2, color="C0" if a == "EGCC" else "C1",
                   label=f"model {names[a]}→{names[b]}")
    ax.set(xlabel="Take-off mass (t)", ylabel="Flights", )
    ax.text(0.97, 0.96, "(b)", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.45)          # room for the legend above the bars
    ax.legend(loc="upper left", handlelength=1.4, handletextpad=0.3, borderpad=0.3, labelspacing=0.25,
              framealpha=0.9, edgecolor="none")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(os.path.join(outdir, "validation.png"), dpi=300)
    plt.close(fig)


def replot(outdir):
    """Redraw validation.png from the saved CSV files, without the PRC data."""
    seg = pd.read_csv(os.path.join(outdir, "fuel_intervals.csv"))
    seg = seg[seg.coverage >= 0.8]
    obs = pd.read_csv(os.path.join(outdir, "tow_flights.csv"))
    tow = pd.read_csv(os.path.join(outdir, "tow_model.csv"))
    make_plots(seg, obs, tow, outdir)
    print(f"wrote {os.path.join(outdir, 'validation.png')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prc2025", default=os.path.expanduser("~/fyp/prc2025data/download"))
    ap.add_argument("--prc2024", default=os.path.expanduser("~/fyp/prc2024data/flights"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "Results_Validation"))
    ap.add_argument("--replot", action="store_true",
                    help="only redraw validation.png from the CSV files in --outdir")
    a = ap.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    if a.replot:
        replot(a.outdir)
        return

    print("1. Fuel check: Poll-Schumann along real A321neo tracks (PRC 2025)")
    seg, flights = fuel_check(a.prc2025, "mach_cruise")
    seg_gs, _ = fuel_check(a.prc2025, "groundspeed")
    seg.to_csv(os.path.join(a.outdir, "fuel_intervals.csv"), index=False)
    flights.to_csv(os.path.join(a.outdir, "fuel_flights.csv"), index=False)
    good = seg.coverage >= 0.8                       # interval well covered by real ADS-B points
    seg_gs = seg_gs[seg_gs.coverage >= 0.8]
    stats = [error_stats(seg, "all intervals"),
             error_stats(seg[good], "intervals with >= 80 % ADS-B coverage"),
             error_stats(seg[good & seg.cruise], "covered level-cruise intervals (headline)")]
    seg = seg[good]                                   # everything below uses covered intervals only
    for route in sorted(seg.route.unique()):
        stats.append(error_stats(seg[seg.route == route], f"route {route}"))
    stats.append(error_stats(seg_gs[seg_gs.cruise], "covered cruise, TAS = ground speed"))
    for lf in (0.6, 1.0):
        s_lf, _ = fuel_check(a.prc2025, "mach_cruise", lf)
        stats.append(error_stats(s_lf[(s_lf.coverage >= 0.8) & s_lf.cruise], f"covered cruise, load factor {lf:.0%}"))
    stats = pd.DataFrame(stats)

    print("2. Take-off mass check: Manchester <-> JFK A321neo (PRC 2024)")
    tow, obs = tow_check(a.prc2024)
    tow.to_csv(os.path.join(a.outdir, "tow_model.csv"), index=False)
    obs.loc[obs.tow.notna(), ["adep", "ades", "tow"]].to_csv(os.path.join(a.outdir, "tow_flights.csv"), index=False)

    cr = stats[stats.subset == "covered level-cruise intervals (headline)"].iloc[0]
    lines = ["# Validation of the advanced Set 1 method (Poll-Schumann) against real A321neo data",
             "# Generated by validation/validate_ps.py; main.py and its results are unchanged.", "",
             "[1. Fuel: Poll-Schumann along real ADS-B tracks vs ACARS fuel, PRC 2025]",
             "# bias = (sum predicted / sum measured - 1); median_abs_% and sd_% are per interval",
             stats.to_string(index=False, float_format=lambda x: f"{x:,.2f}"), "",
             f"Suggested Monte Carlo inputs from the cruise intervals: Poll-Schumann bias {cr['bias_%']:+.1f} %, "
             f"interval scatter (sd) {cr['sd_%']:.1f} %.",
             "Note: interval scatter includes wind and ACARS rounding, so it is an upper bound on model error",
             "for a whole year of flights; the bias is the part that does not average out.", "",
             "[2. Take-off mass and flight time: Manchester <-> JFK A321neo, PRC 2024 (2022)]",
             tow.to_string(index=False, float_format=lambda x: f"{x:,.1f}"), ""]
    with open(os.path.join(a.outdir, "validation.dat"), "w") as f:
        f.write("\n".join(lines) + "\n")
    make_plots(seg, obs, tow, a.outdir)
    print("\n".join(lines))
    print(f"wrote {a.outdir}")


if __name__ == "__main__":
    main()