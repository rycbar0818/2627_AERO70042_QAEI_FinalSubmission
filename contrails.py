"""
contrails.py - Set 3 basic method: pre-calculated pyContrails results.

QAEI_Contrails/ATLANTIC_MM.npz holds 'ef', the contrail energy forcing (J) of one LHR -> BOS flight leaving at 09:00 UTC on each day of 2019. 
Following the spec, assume the return flight to have the same forcing.

    mean EF per flight = mean(ef)
    mean EF per km     = mean(ef) / distance_in_km
    annual EF          = mean(ef) x flights per year (730.5)

Net warming flights: ef > 0. Net cooling flights: ef < 0.
"""

import glob
import os
import numpy as np

import config as C


def load_contrails(data_dir, name=C.DATA_NAME):
    files = sorted(glob.glob(os.path.join(data_dir, "QAEI_Contrails", f"{name}_??.npz")))
    if len(files) != 12:
        raise FileNotFoundError(f"expected 12 {name}_MM.npz files, found {len(files)}")
    ef, monthly = [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        ef.append(z["ef"].astype(float))
        monthly.append(float(z["ef"].mean()))
        dist, waypoints = float(z["distance_in_km"]), z["waypoints"]
    return {"ef": np.concatenate(ef), "monthly_mean_ef": np.array(monthly),
            "distance_km": dist, "waypoints": waypoints}


def contrail_summary(data_dir, ef_scale=1.0):
    """Annual contrail forcing and warming/cooling fractions.

    ef_scale multiplies every flight's EF (** SAF scenario: weaker contrails).
    """
    c = load_contrails(data_dir)
    ef = c["ef"] * ef_scale
    return {
        "n_days": len(ef),
        "distance_km": c["distance_km"],
        "mean_ef_per_flight_J": float(ef.mean()),
        "mean_ef_per_km_J": float(ef.mean() / c["distance_km"]),
        "annual_ef_J": float(ef.mean() * C.FLIGHTS_PER_YEAR),
        "annual_ef_warming_J": float(ef[ef > 0].sum() / len(ef) * C.FLIGHTS_PER_YEAR),
        "annual_ef_cooling_J": float(ef[ef < 0].sum() / len(ef) * C.FLIGHTS_PER_YEAR),
        "frac_warming": float((ef > 0).mean()),
        "frac_cooling": float((ef < 0).mean()),
        "frac_none": float((ef == 0).mean()),
        "monthly_mean_ef": c["monthly_mean_ef"] * ef_scale,
    }