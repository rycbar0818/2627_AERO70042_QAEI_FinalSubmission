"""
era5_route_wind.py - mean jet-level westerly on the LHR-BOS great circle from ERA5 (2019).

Sets config.MEAN_ZONAL_WIND_MS for the advanced method. Input: ERA5 pressure-level u and v
(Copernicus Climate Data Store, "ERA5 hourly data on pressure levels"), 300/250/225/200 hPa,
38-60 N, 75 W-5 E, 2019, at 09, 12, 15 and 18 UTC (the hours a 09:00 UTC departure is airborne).
The NetCDF files are not in this repository (licence and size); pass their paths:

    python3 validation/era5_route_wind.py era5_jan-apr.nc era5_may-aug.nc era5_sep-dec.nc

Output: validation/Results_Validation/era5_route_wind.dat
The wind at FL370 (216.9 hPa in ISA) is interpolated in log-pressure between 225 and 200 hPa.
"""
import os
import sys

import numpy as np
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config as C  # noqa: E402

P_FL370_HPA = 216.9


def great_circle(lat1, lon1, lat2, lon2, n=300):
    p1, l1, p2, l2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.array([np.cos(p1) * np.cos(l1), np.cos(p1) * np.sin(l1), np.sin(p1)])
    b = np.array([np.cos(p2) * np.cos(l2), np.cos(p2) * np.sin(l2), np.sin(p2)])
    om = np.arccos(a @ b)
    f = np.linspace(0, 1, n)[:, None]
    v = (np.sin((1 - f) * om) * a + np.sin(f * om) * b) / np.sin(om)
    return np.degrees(np.arcsin(v[:, 2])), np.degrees(np.arctan2(v[:, 1], v[:, 0]))


def main(files):
    ds = xr.concat([xr.open_dataset(f)[["u", "v"]] for f in files], "valid_time").sortby("valid_time")
    lat, lon = great_circle(C.ORIGIN["lat"], C.ORIGIN["lon"], C.DESTINATION["lat"], C.DESTINATION["lon"])
    # unit vector of the eastbound track (BOS -> LHR) at each point
    la, lo = np.radians(lat), np.radians(lon)
    e, n = -np.gradient(lo) * np.cos(la), -np.gradient(la)
    s = np.hypot(e, n)
    e, n = e / s, n / s
    L, O = xr.DataArray(lat, dims="p"), xr.DataArray(lon, dims="p")

    def at(level):
        u = ds.u.sel(pressure_level=level).interp(latitude=L, longitude=O)
        v = ds.v.sel(pressure_level=level).interp(latitude=L, longitude=O)
        return u.mean("p"), (u * e + v * n).mean("p")     # zonal, along-track (tail wind eastbound)

    w = (np.log(225.0) - np.log(P_FL370_HPA)) / (np.log(225.0) - np.log(200.0))
    u225, a225 = at(225.0)
    u200, a200 = at(200.0)
    u_fl, a_fl = (1 - w) * u225 + w * u200, (1 - w) * a225 + w * a200
    daily = a_fl.resample(valid_time="1D").mean()
    t = ds.valid_time.values
    lines = [
        "# ERA5 2019 wind on the LHR-BOS great circle at FL370 (log-p interpolation 225-200 hPa)",
        f"# {len(t)} times, {len(np.unique(t.astype('datetime64[D]')))} days, {str(t[0])[:16]} to {str(t[-1])[:16]}",
        f"Annual mean zonal wind (westerly)          {float(u_fl.mean()):6.1f}  m s-1",
        f"Annual mean along-track wind (eastbound)   {float(a_fl.mean()):6.1f}  m s-1",
        f"Day-to-day SD of along-track wind          {float(daily.std()):6.1f}  m s-1",
        f"5-95 % of daily along-track wind     {float(daily.quantile(0.05)):6.1f} to {float(daily.quantile(0.95)):.1f}  m s-1",
        "# monthly mean along-track wind (m s-1), Jan..Dec",
        " ".join(f"{x:.1f}" for x in a_fl.groupby("valid_time.month").mean().values),
    ]
    for name, months in (("DJF", [12, 1, 2]), ("MAM", [3, 4, 5]), ("JJA", [6, 7, 8]), ("SON", [9, 10, 11])):
        sel = a_fl.sel(valid_time=a_fl.valid_time.dt.month.isin(months))
        lines.append(f"{name} mean along-track wind              {float(sel.mean()):6.1f}  m s-1")
    out = os.path.join(HERE, "Results_Validation", "era5_route_wind.dat")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])