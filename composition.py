"""
composition.py - Set 2 basic method (Tutorial 2): ozone and PM2.5 response to NOx.

GEOS-Chem was run with 28.1 Gg/yr of NOx on the ATLANTIC route ("case") and without
it ("baseline"). The response is assumed to be linear in the NOx emitted:

    k = (airline NOx in kg/yr) / 28.1e6 kg/yr
    change in any field = k * (case - baseline)

Tutorial 2 steps and routines here: calc_burden, calc_column, calc_exposure.
"""

import os
import numpy as np

import config as C

REQUIRED_KEYS = ("mean_sfc_O3", "mean_sfc_PM", "mean_global_O3", "mean_global_air_mass", "cs_area")


# -----------------------------------------------------------------------------
# Loading the GEOS-Chem files
# -----------------------------------------------------------------------------
def _try_load_gc(path):
    """Load a GEOS-Chem .npz if it exists and has the expected variables, else None."""
    if not os.path.exists(path):
        return None
    try:
        z = np.load(path)
        if all(k in z.files for k in REQUIRED_KEYS):
            return {k: z[k] for k in z.files}
    except Exception:
        pass
    return None


def load_gc_pair(data_dir):
    """Return (case, baseline, info) for the ATLANTIC run and the no-perturbation run."""
    gc_dir = os.path.join(data_dir, "GC_Output")
    case = case_name = None
    for name in C.GC_CASE_FILES:
        case = _try_load_gc(os.path.join(gc_dir, name))
        if case is not None:
            case_name = name
            break
    if case is None:
        raise FileNotFoundError(f"No valid ATLANTIC GEOS-Chem output in {gc_dir} (tried {C.GC_CASE_FILES})")

    for name in C.GC_BASELINE_FILES:
        base = _try_load_gc(os.path.join(gc_dir, name))
        if base is not None:
            return case, base, {"mode": "real", "case": case_name, "baseline": name}

    base = _try_load_gc(os.path.join(gc_dir, C.GC_INFERRED_BASELINE))
    if base is None:
        raise FileNotFoundError(f"No baseline GEOS-Chem output in {gc_dir}")
    return case, base, {"mode": "inferred-baseline", "case": case_name, "baseline": C.GC_INFERRED_BASELINE}


# -----------------------------------------------------------------------------
# Tutorial 2 steps and routines
# -----------------------------------------------------------------------------
def calc_burden(o3_mass_kg):
    """Tutorial 2: total global mass (kg) of a species.
    burden = sum(vv * m_air) * M_O3 / M_air. 
    """
    return float(np.sum(o3_mass_kg, dtype=np.float64))


def calc_column(o3_mass_kg, area_m2):
    """Tutorial 2: ozone column (Dobson units) in each surface cell [6, 48, 48].
    mol/m2 = (sum over levels of kg O3) / M_O3 / area;  DU = (mol/m2) / 4.4615e-4.
    """
    mol_per_m2 = np.sum(o3_mass_kg, axis=0, dtype=np.float64) / C.M_O3 / area_m2
    return mol_per_m2 / C.DU_MOL_PER_M2


def calc_exposure(concentration, population):
    """Tutorial 2: population-weighted mean exposure = sum(P * dX) / sum(P)."""
    return float(np.sum(population * concentration) / np.sum(population))


# -----------------------------------------------------------------------------
# Scaled response for one airline
# -----------------------------------------------------------------------------
def composition_response(case, base, nox_kg, population):
    """All Set 2 quantities for an annual NOx emission (kg, NO2 basis)."""
    k = nox_kg / C.GC_REFERENCE_NOX_KG
    area = case["cs_area"]
    d_o3_mass = case["mean_global_O3"].astype(np.float64) - base["mean_global_O3"].astype(np.float64)

    d_o3_sfc_ppbv = k * (case["mean_sfc_O3"] - base["mean_sfc_O3"]) * 1e9            # mol/mol -> ppbv
    d_pm_sfc_ugm3 = k * (case["mean_sfc_PM"].astype(float) - base["mean_sfc_PM"].astype(float))
    d_col_du = k * calc_column(d_o3_mass, area)
    return {
        "scale_factor": k,
        "d_o3_global_tg": k * calc_burden(d_o3_mass) / 1e9,
        "d_col_mean_du": float((d_col_du * area).sum() / area.sum()),
        "d_o3_sfc_ppbv": d_o3_sfc_ppbv,
        "d_pm_sfc_ugm3": d_pm_sfc_ugm3,
        "d_o3_sfc_pptv": d_o3_sfc_ppbv * 1e3,                 # for Ozone.png
        "d_pm_sfc_ngm3": d_pm_sfc_ugm3 * 1e3,                 # for PM.png
        "o3_exposure_ppbv": calc_exposure(d_o3_sfc_ppbv, population),
        "pm_exposure_ugm3": calc_exposure(d_pm_sfc_ugm3, population),
        "d_o3_sfc_areamean_pptv": float((d_o3_sfc_ppbv * area).sum() / area.sum() * 1e3),
        "d_pm_sfc_areamean_ngm3": float((d_pm_sfc_ugm3 * area).sum() / area.sum() * 1e3),
    }