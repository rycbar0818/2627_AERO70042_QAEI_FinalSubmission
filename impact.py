"""
impact.py - Set 4 basic method (Tutorials 2 and 4): climate, health, money.

Tutorial 4 routines: pm25_to_morts, o3_to_morts, calc_us_vsl, co2e_to_usd, deaths_to_usd, plus aggregate_co2e and contrail_co2e.

Climate
    CO2       kg CO2 (GWP = 1)
    NOx       kg NOx x 34.7                         (Lee et al. 2021 GWP100)
    contrails EF x 0.42 / (AGWP100_CO2 x A_earth x s/yr)   (Teoh et al. 2020)
    
Health
    deaths = P30+ x y0 x (exp(beta x dX) - 1), dX = population-weighted change
    
Money
    climate: t CO2-eq x SCC (226 USD2024/t)
    health:  deaths x VSL  (US EPA VSL brought to 2024, about 12.9 M USD)
"""

import os
import numpy as np

import config as C


# -----------------------------------------------------------------------------
# Climate
# -----------------------------------------------------------------------------
def contrail_co2e(ef_J):
    """Contrail energy forcing (J) -> kg CO2-equivalent over 100 years."""
    return ef_J * C.CONTRAIL_ERF_RF / C.EF_PER_KG_CO2_J


def aggregate_co2e(co2_kg, nox_kg, contrail_ef_J):
    """climate impacts in tonnes CO2-eq."""
    co2_t = co2_kg / 1e3
    nox_t = nox_kg * C.GWP100_NOX / 1e3
    con_t = contrail_co2e(contrail_ef_J) / 1e3
    return {"co2_tco2e": co2_t, "nox_tco2e": nox_t, "co2_nox_tco2e": co2_t + nox_t,
            "contrail_tco2e": con_t, "total_tco2e": co2_t + nox_t + con_t}


# -----------------------------------------------------------------------------
# Population (used to weight the exposure)
# -----------------------------------------------------------------------------
def load_population(data_dir, grid):
    """Population per C48 cell -> pop[6,48,48].

    Use GC_Output/Population_2015_c48.nc
    """
    path = os.path.join(data_dir, "GC_Output", C.GC_POP_FILE)
    if os.path.exists(path):
        try:
            import xarray as xr
            with xr.open_dataset(path) as ds:
                for name, var in ds.data_vars.items():
                    if var.size == 6 * 48 * 48:
                        pop = np.nan_to_num(np.asarray(var.values, float).reshape(6, 48, 48))
                        if pop.sum() > 1e9:
                            return pop, f"population from {C.GC_POP_FILE} (variable '{name}')"
        except Exception:
            pass
    return _standin_population(grid)


def _standin_population(grid):
    """STAND-IN is built from the Natural Earth populated-places data set (city populations put in the nearest C48 cell).
    """
    centres = grid["centres"].reshape(-1, 3)
    pop = np.zeros(centres.shape[0])
    try:
        import cartopy.io.shapereader as shpreader
        shp = shpreader.natural_earth(resolution="10m", category="cultural", name="populated_places")
        lon, lat, p = [], [], []
        for rec in shpreader.Reader(shp).records():
            v = rec.attributes.get("POP_MAX") or rec.attributes.get("pop_max") or 0
            if v and v > 0:
                lon.append(rec.geometry.x); lat.append(rec.geometry.y); p.append(float(v))
        lon, lat = np.radians(lon), np.radians(lat)
        xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        np.add.at(pop, np.argmax(xyz @ centres.T, axis=1), p)
        note = ("STAND-IN population weighting: Natural Earth city populations on the C48 grid "
                "(Population_2015_c48.nc in the download is not a population file)")
    except Exception as exc:
        pop[:] = 1.0
        note = f"STAND-IN population weighting: uniform ({exc.__class__.__name__})"
    pop *= C.WORLD_POPULATION / pop.sum()
    return pop.reshape(6, 48, 48), note


# -----------------------------------------------------------------------------
# Health
# -----------------------------------------------------------------------------
def pm25_to_morts(delta_pm_ugm3):
    """T4 NEW ROUTINE: deaths/yr from a population-weighted PM2.5 change (ug/m3)."""
    return C.POP_30PLUS * C.PM_Y0 * (np.exp(C.PM_BETA * delta_pm_ugm3) - 1.0)


def o3_to_morts(delta_o3_ppbv):
    """T4 NEW ROUTINE: deaths/yr from a population-weighted ozone change (ppbv)."""
    return C.POP_30PLUS * C.O3_Y0 * (np.exp(C.O3_BETA * delta_o3_ppbv) - 1.0)


# -----------------------------------------------------------------------------
# Valuation
# -----------------------------------------------------------------------------
def calc_us_vsl():
    """US VSL in 2024 dollars.

    V_2024 = V_2006 x (G_2024/G_2006)^0.7 x (D_2024/D_2006)
    with G = real GDP per capita and D = GDP price deflator.
    """
    return C.VSL_US_2006 * C.VSL_GDP_PC_RATIO ** C.VSL_INCOME_ELASTICITY * C.VSL_DEFLATOR_RATIO


def co2e_to_usd(tco2e, scc=C.SCC_USD_PER_TCO2):
    return tco2e * scc


def deaths_to_usd(deaths, vsl=None):
    return deaths * (calc_us_vsl() if vsl is None else vsl)


def monetize_impacts(clim, o3_deaths, pm_deaths, scc=C.SCC_USD_PER_TCO2):
    v = {"usd_co2": co2e_to_usd(clim["co2_tco2e"], scc),
         "usd_nox": co2e_to_usd(clim["nox_tco2e"], scc),
         "usd_contrail": co2e_to_usd(clim["contrail_tco2e"], scc),
         "usd_ozone": deaths_to_usd(o3_deaths),
         "usd_pm": deaths_to_usd(pm_deaths)}
    v["usd_climate"] = v["usd_co2"] + v["usd_nox"] + v["usd_contrail"]
    v["usd_air_quality"] = v["usd_ozone"] + v["usd_pm"]
    v["usd_total"] = v["usd_climate"] + v["usd_air_quality"]
    return v