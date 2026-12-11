"""
emissions.py - Set 1 (Tutorial 1 and 2).

    Tutorial 1:  calc_LTO, cruise_mission, cruise_fuel, NOx_EI, nvPM_EI
    Tutorial 2:  calc_waypoints (and grid_fuel to put fuel on the 1x1 deg x 100 m grid)

    1. cruise_mission: great-circle distance and cruise time at Mach 0.78.
    2. cruise_fuel:    Breguet range equation, m_fuel = m_end (exp(cD) - 1).
    3. NOx_EI:         BFFM2 (ICAO data -> sea-level fuel flow -> log-log interpolation -> altitude/humidity correction).
    4. nvPM_EI:        BFFM2-style interpolation of the ICAO nvPM data.
    Only cruise is counted (spec), the whole great circle is treated as cruise and outbound and return are identical.

ADVANCED method
    1. build_trajectory: climb / cruise / descent along the great circle with a mean westerly wind, so westbound and eastbound flights differ.
    2. Poll-Schumann aircraft performance model (pycontrails PSFlight) gives the fuel flow and mass at every 30-second waypoint.
    3. pycontrails Emissions: BFFM2 NOx and MEEM2 nvPM (number and mass) at every waypoint, for the same PW1100G ICAO entry.
    4. Only the cruise waypoints are summed for numerical.dat.
    5. advanced_monte_carlo: repeats 1-4 with random load factor, cruise level, Mach, wind and model errors to give 5-95 % ranges.
"""

import numpy as np
import pandas as pd

import config as C


# =============================================================================
# Geometry
# =============================================================================
def great_circle_distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km: D = R * arccos(sin p1 sin p2 + cos p1 cos p2 cos dlon)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    cos_angle = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return C.R_EARTH_KM * np.arccos(np.clip(cos_angle, -1, 1))


def calc_waypoints(start, end, N):
    """N evenly spaced (lat, lon) points along the great circle.

    start/end are (lat, lon) tuples in degrees. Uses spherical linear interpolation between the two unit vectors.
    """
    return _points_at_fractions(start, end, np.linspace(0.0, 1.0, N))


def _unit_vector(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _points_at_fractions(start, end, fractions):
    p1, p2 = _unit_vector(*start), _unit_vector(*end)
    omega = np.arccos(np.clip(p1 @ p2, -1, 1))          # angle between the airports
    f = np.asarray(fractions, dtype=float)[:, None]
    p = (np.sin((1 - f) * omega) * p1 + np.sin(f * omega) * p2) / np.sin(omega)
    lat = np.degrees(np.arcsin(p[:, 2]))
    lon = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    return np.column_stack([lat, lon])


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial heading (degrees clockwise from north) from point 1 to point 2."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(x, y)) % 360


def route_endpoints(direction):
    """('out' = LHR->BOS, 'back' = BOS->LHR) -> (origin dict, destination dict)."""
    return (C.ORIGIN, C.DESTINATION) if direction == "out" else (C.DESTINATION, C.ORIGIN)


# =============================================================================
# Atmosphere
# =============================================================================
def isa(alt_m):
    """NOTE TO SELF: temperature (K), pressure (Pa), speed of sound (m/s)."""
    alt_m = np.asarray(alt_m, dtype=float)
    T = np.where(alt_m < 11000.0, 288.15 - 0.0065 * alt_m, 216.65)
    p_trop = 101325.0 * (1 - 0.0065 * np.minimum(alt_m, 11000.0) / 288.15) ** 5.25588
    p = np.where(alt_m < 11000.0, p_trop,
                 22632.06 * np.exp(-C.G0 * (alt_m - 11000.0) / (287.053 * 216.65)))
    a = np.sqrt(1.4 * 287.053 * T)
    return T, p, a


# =============================================================================
# Tutorial 1 routines
# =============================================================================
def calc_LTO(ei_vec, fuel_flow_vec, times_s=C.LTO_TIMES_S, n_engines=C.N_ENGINES):
    """fuel (kg) and emission (kg) for one LTO cycle.

    E_LTO = sum over the 4 modes of fuel_flow * EI * time. 
    ei_vec in g/kg (or particles/kg); returns (fuel_kg, emission in the same mass unit / 1000).
    """
    fuel = n_engines * np.sum(fuel_flow_vec * times_s)
    emis = n_engines * np.sum(fuel_flow_vec * times_s * ei_vec)
    return fuel, emis


def cruise_mission(origin, destination, mach, alt_m=C.CRUISE_ALT_M):
    """distance (km) and cruise time (s) between two (lat, lon) tuples.

    Speed of sound a = sqrt(gamma R T) at the cruise temperature, V = a * M (T1 p.6).
    """
    D_km = great_circle_distance_km(*origin, *destination)
    T, _, a = isa(alt_m)
    V = mach * a
    return D_km, D_km * 1e3 / V, V


def cruise_fuel(L_over_D, distance_km, mass_end, lhv=C.LHV_J_PER_KG, eta=C.ETA_OVERALL):
    """Breguet range equation.

        m_fuel = m_end * (exp(c * D) - 1),   c = g / (L/D * LHV * eta_overall)

    mass_end is the mass at the END of cruise (empty aircraft + payload + any reserve) = fuel needed to carry that mass the distance D.
    """
    c = C.G0 / (L_over_D * lhv * eta)
    return mass_end * (np.exp(c * distance_km * 1e3) - 1.0)


def sea_level_fuel_flow(fuel_flow_per_engine, mach, T, p):
    """BFFM2 step 2 (T1 p.9): W_ff,SL = W_f * theta^3.8 / delta * exp(0.2 M^2)."""
    theta, delta = T / 288.15, p / 101325.0
    return fuel_flow_per_engine * theta ** 3.8 / delta * np.exp(0.2 * mach ** 2)


def _loglog_interp(x, xp, fp):
    """Straight-line interpolation in log10-log10 space (BFFM2 step 3), clamped at the ends."""
    order = np.argsort(xp)
    return 10 ** np.interp(np.log10(x), np.log10(np.asarray(xp)[order]),
                           np.log10(np.asarray(fp)[order]))


def _icao_installed_fuel_flow():
    return C.ICAO_FUEL_FLOW * C.BFFM2_INSTALL_FACTORS


def NOx_EI(ei_vec, M, T, p, ff, q=C.CRUISE_SPECIFIC_HUMIDITY):
    """cruise NOx emission index (g/kg) by BFFM2 (T1 p.9-11).

    ei_vec: the four ICAO EI NOx values; ff: in-flight fuel flow per engine (kg/s);
    M, T, p: Mach, static temperature (K) and pressure (Pa); q: specific humidity.
        EI_SL  = log-log interpolation of ICAO EI against installed ICAO fuel flow
        EI_alt = EI_SL * (delta^1.02 / theta^3.3)^0.5 * exp(H),  H = -19 (q - 0.0063)
    """
    ff_sl = sea_level_fuel_flow(ff, M, T, p)
    ei_sl = _loglog_interp(ff_sl, _icao_installed_fuel_flow(), ei_vec)
    theta, delta = T / 288.15, p / 101325.0
    H = -19.0 * (q - 0.0063)
    return ei_sl * np.sqrt(delta ** 1.02 / theta ** 3.3) * np.exp(H)


def nvPM_EI(ei_mat, M, T, p, ff):
    """BFFM2: nvPM mass (mg/kg) and number (#/kg) EI at cruise.

    ei_mat: 2 x 4 array, row 0 = ICAO nvPM mass EI, row 1 = ICAO nvPM number EI.
    BFFM2 has no altitude correction for soot, so the EI is simply interpolated
    (log-log) at the sea-level-equivalent fuel flow.
    """
    ff_sl = sea_level_fuel_flow(ff, M, T, p)
    ff_icao = _icao_installed_fuel_flow()
    return _loglog_interp(ff_sl, ff_icao, ei_mat[0]), _loglog_interp(ff_sl, ff_icao, ei_mat[1])


# =============================================================================
# BASIC METHOD
# =============================================================================
def basic_flight(direction="out", n_points=600):
    """One flight, cruise only. Returns totals and segments."""
    o, d = route_endpoints(direction)
    D_km, t_cruise, V = cruise_mission((o["lat"], o["lon"]), (d["lat"], d["lon"]), C.CRUISE_MACH)
    m_end = C.OEW_KG + C.PAYLOAD_KG + C.RESERVE_FUEL_KG
    fuel = cruise_fuel(C.CRUISE_LD, D_km, m_end)
    ff_engine = fuel / t_cruise / C.N_ENGINES          # mean fuel flow per engine (kg/s)

    T, p, _ = isa(C.CRUISE_ALT_M)
    ei_nox = float(NOx_EI(C.ICAO_EI_NOX, C.CRUISE_MACH, T, p, ff_engine))
    ei_m, ei_n = nvPM_EI(np.vstack([C.ICAO_EI_NVPM_M, C.ICAO_EI_NVPM_N]), C.CRUISE_MACH, T, p, ff_engine)

    # Spread the fuel evenly along the route for the fuel-burn map
    pts = calc_waypoints((o["lat"], o["lon"]), (d["lat"], d["lon"]), n_points + 1)
    mid = _points_at_fractions((o["lat"], o["lon"]), (d["lat"], d["lon"]),
                               (np.arange(n_points) + 0.5) / n_points)
    seg = pd.DataFrame({"lat": mid[:, 0], "lon": mid[:, 1], "alt": C.CRUISE_ALT_M,
                        "fuel": fuel / n_points})
    return {
        "distance_km": D_km, "time_h": t_cruise / 3600, "tas_ms": V,
        "mass_end_kg": m_end, "takeoff_mass_kg": m_end + fuel, "fuel_kg": fuel,
        "ff_per_engine": ff_engine, "ei_nox": ei_nox, "ei_nvpm_m": float(ei_m), "ei_nvpm_n": float(ei_n),
        "nox_kg": fuel * ei_nox / 1e3, "nvpm_kg": fuel * float(ei_m) * 1e-6, "nvpm_n": fuel * float(ei_n),
        "segments": seg, "waypoints": pts,
    }


def basic_annual():
    """Annual cruise totals with the basic method (outbound = return)."""
    out, back = basic_flight("out"), basic_flight("back")
    n = C.FLIGHTS_PER_YEAR / 2                     # flights per direction per year
    tot = {k: n * (out[k] + back[k]) for k in ("fuel_kg", "nox_kg", "nvpm_n", "nvpm_kg")}
    tot["co2_kg"] = C.EI_CO2 * tot["fuel_kg"]
    segs = pd.concat([out["segments"], back["segments"]])
    segs["fuel"] *= n
    tot["segments"] = segs
    tot["per_flight"] = {"out": {k: v for k, v in out.items() if k not in ("segments", "waypoints")},
                         "back": {k: v for k, v in back.items() if k not in ("segments", "waypoints")}}
    return tot


# =============================================================================
# ADVANCED METHOD
# =============================================================================
def build_trajectory(direction="out", cruise_fl=C.ADV_CRUISE_FL, mach=C.CRUISE_MACH,
                     zonal_wind=C.MEAN_ZONAL_WIND_MS, dt=C.PROFILE_DT_S):
    """Climb / cruise / descent along the great circle, one point every dt seconds.

    Ground speed = true airspeed + along-track part of a uniform westerly wind.
    Returns a DataFrame with time t (s), along-track distance s (m), altitude, true_airspeed, phase, latitude, longitude.
    """
    o, d = route_endpoints(direction)
    start, end = (o["lat"], o["lon"]), (d["lat"], d["lon"])
    dist_m = great_circle_distance_km(*start, *end) * 1e3
    cruise_alt = cruise_fl * 100 * 0.3048
    _, _, a_cr = isa(cruise_alt)
    tas_cruise = mach * a_cr
    climb_rate = C.CLIMB_RATE_FPM * 0.3048 / 60
    descent_rate = C.DESCENT_RATE_FPM * 0.3048 / 60

    def along_wind(s):
        """Westerly wind projected on the local track direction (negative = head wind)."""
        f = np.clip(s / dist_m, 0, 0.999)
        pts = _points_at_fractions(start, end, [f, min(f + 1e-3, 1.0)])
        brg = bearing_deg(pts[0, 0], pts[0, 1], pts[1, 0], pts[1, 1])
        return zonal_wind * np.sin(np.radians(brg))

    # where to start the descent (top of descent), using the mean along-track wind
    w_mean = np.mean([along_wind(s) for s in np.linspace(0, dist_m, 20)])
    s_tod = dist_m - (cruise_alt / descent_rate) * (C.CLIMB_TAS_MS + w_mean)

    rows, t, s, alt = [], 0.0, 0.0, 0.0
    while s < dist_m:
        if alt < cruise_alt - 1 and s < s_tod:
            phase, tas, vz = "climb", C.CLIMB_TAS_MS, climb_rate
        elif s < s_tod:
            phase, tas, vz = "cruise", tas_cruise, 0.0
        else:
            phase, tas, vz = "descent", C.CLIMB_TAS_MS, -descent_rate
        rows.append((t, s, alt, tas, phase))
        s += max(tas + along_wind(s), 50.0) * dt
        t += dt
        alt = float(np.clip(alt + vz * dt, 0.0, cruise_alt))
        if phase == "descent" and alt <= 0.0:
            break
    df = pd.DataFrame(rows, columns=["t", "s", "altitude", "true_airspeed", "phase"])
    df["s"] = df["s"].clip(upper=dist_m)
    pts = _points_at_fractions(start, end, df["s"] / dist_m)
    df["latitude"], df["longitude"] = pts[:, 0], pts[:, 1]
    df["altitude"] = df["altitude"].clip(lower=10.0)
    return df


def run_ps_flight(traj, load_factor=C.LOAD_FACTOR, flight_id="LHR-BOS"):
    """Poll-Schumann fuel flow + BFFM2 NOx + MEEM2 nvPM on one trajectory (pycontrails)."""
    from pycontrails import Flight
    from pycontrails.models.ps_model import PSFlight
    from pycontrails.models.emissions import Emissions

    T, p, _ = isa(traj["altitude"].to_numpy())
    time = pd.Timestamp("2019-06-01T09:00") + pd.to_timedelta(traj["t"], unit="s")
    fl = Flight(longitude=traj["longitude"].to_numpy(), latitude=traj["latitude"].to_numpy(),
                altitude=traj["altitude"].to_numpy(), time=time.to_numpy(),
                aircraft_type=C.AIRCRAFT_TYPE, flight_id=flight_id,
                engine_uid=C.ENGINE_UID, n_engine=C.N_ENGINES,
                passenger_load_factor=load_factor, cargo_load_factor=load_factor)
    fl["air_temperature"] = T                       # ISA, no weather data needed
    fl["true_airspeed"] = traj["true_airspeed"].to_numpy()
    fl["specific_humidity"] = np.full(len(T), C.CRUISE_SPECIFIC_HUMIDITY)

    fl = PSFlight().eval(fl)                        # fuel_flow, aircraft_mass, thrust ...
    fl = Emissions(use_meem=True).eval(fl)          # nox_ei, nvpm_ei_n, nvpm_ei_m (kg/kg, #/kg)
    df = fl.dataframe.copy()
    df["phase"] = traj["phase"].to_numpy()
    dt = np.diff(df["time"].to_numpy()).astype("timedelta64[s]").astype(float)
    df["fuel_seg"] = np.append(df["fuel_flow"].to_numpy()[:-1] * dt, 0.0)   # kg on each step
    df.attrs["takeoff_mass"] = float(df["aircraft_mass"].iloc[0])
    return df


def summarise_ps(df, cruise_only=True):
    """Add up fuel and emissions over a PS flight (cruise only)."""
    m = (df["phase"] == "cruise") if cruise_only else np.ones(len(df), bool)
    fuel = df.loc[m, "fuel_seg"]
    return {"fuel_kg": float(fuel.sum()),
            "nox_kg": float((fuel * df.loc[m, "nox_ei"]).sum()),
            "nvpm_n": float((fuel * df.loc[m, "nvpm_ei_n"]).sum()),
            "nvpm_kg": float((fuel * df.loc[m, "nvpm_ei_m"]).sum())}


def advanced_annual(cruise_fl=C.ADV_CRUISE_FL, mach=C.CRUISE_MACH, zonal_wind=C.MEAN_ZONAL_WIND_MS,
                    load_factor=C.LOAD_FACTOR, keep_segments=True):
    """Annual cruise totals with the advanced (PS) method."""
    n = C.FLIGHTS_PER_YEAR / 2
    res, tot, tot_full, seg_list = {"per_flight": {}}, {}, {}, []
    for direction in ("out", "back"):
        df = run_ps_flight(build_trajectory(direction, cruise_fl, mach, zonal_wind), load_factor, direction)
        s_cr, s_full = summarise_ps(df, True), summarise_ps(df, False)
        cr = df["phase"] == "cruise"
        w = df.loc[cr, "fuel_seg"] + 1e-12
        res["per_flight"][direction] = {
            **s_cr, "fuel_full_kg": s_full["fuel_kg"], "takeoff_mass_kg": df.attrs["takeoff_mass"],
            "time_h": (df["time"].iloc[-1] - df["time"].iloc[0]).total_seconds() / 3600,
            "cruise_ff_per_engine": float(df.loc[cr, "fuel_flow"].mean() / C.N_ENGINES),
            "cruise_ei_nox": float(1e3 * np.average(df.loc[cr, "nox_ei"], weights=w)),
            "cruise_ei_nvpm_n": float(np.average(df.loc[cr, "nvpm_ei_n"], weights=w)),
            "profile": df,
        }
        for k, v in s_cr.items():
            tot[k] = tot.get(k, 0.0) + n * v
        for k, v in s_full.items():
            tot_full[k] = tot_full.get(k, 0.0) + n * v
        if keep_segments:
            seg_list.append(pd.DataFrame({"lon": df.loc[cr, "longitude"], "lat": df.loc[cr, "latitude"],
                                          "alt": df.loc[cr, "altitude"], "fuel": df.loc[cr, "fuel_seg"] * n}))
    res.update(tot)
    res["co2_kg"] = C.EI_CO2 * tot["fuel_kg"]
    res["full_flight"] = tot_full
    if keep_segments:
        res["segments"] = pd.concat(seg_list)
    return res


def advanced_monte_carlo(n_samples=C.MC_SAMPLES, seed=C.MC_SEED, progress=True):
    """Monte Carlo of the advanced method's annual cruise fuel, NOx and nvPM.

    Each sample draws one set of conditions (load factor, cruise level, Mach, wind) and model errors (Poll-Schumann fuel, BFFM2 NOx, MEEM nvPM) 
    and applies it to the whole year (uncertainty in the annual mean).
    """
    rng = np.random.default_rng(seed)
    S = C.MC_SPREAD
    it = range(n_samples)
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(it, desc="Monte Carlo (advanced)", ncols=80)
        except ImportError:
            pass
    rows = []
    for _ in it:
        lf = float(np.clip(rng.normal(C.LOAD_FACTOR, S["load_factor_sd"]), 0.4, 1.0))
        fl = int(rng.choice(S["cruise_fl_choices"]))
        mach = float(rng.normal(C.CRUISE_MACH, S["mach_sd"]))
        wind = float(rng.normal(C.MEAN_ZONAL_WIND_MS, S["wind_sd_ms"]))
        try:
            r = advanced_annual(fl, mach, wind, lf, keep_segments=False)
        except Exception:
            continue                                  # combination outside the flight envelope
        f_ps = rng.normal(1.0, S["ps_fuel_sd"])
        f_nox = rng.normal(1.0, S["ei_nox_sd"])
        f_nvpm = 10 ** rng.normal(0.0, S["ei_nvpm_log10_sd"])
        rows.append({"load_factor": lf, "cruise_fl": fl, "mach": mach, "zonal_wind": wind,
                     "fuel_kg": r["fuel_kg"] * f_ps, "nox_kg": r["nox_kg"] * f_ps * f_nox,
                     "nvpm_n": r["nvpm_n"] * f_ps * f_nvpm, "nvpm_kg": r["nvpm_kg"] * f_ps * f_nvpm})
    return pd.DataFrame(rows)


# =============================================================================
# Tutorial 2 Routine: Gridding (1 deg x 1 deg x 100 m)
# =============================================================================
def grid_fuel(segments):
    """Bin segment fuel onto the 1x1 deg x 100 m grid -> (fuel3d[z, lat, lon] kg, lon_e, lat_e, z_e)."""
    lon_e = np.arange(-180, 180 + C.GRID_DLON, C.GRID_DLON)
    lat_e = np.arange(-90, 90 + C.GRID_DLAT, C.GRID_DLAT)
    z_e = np.arange(0, C.GRID_ZTOP_M + C.GRID_DZ_M, C.GRID_DZ_M)
    lon = ((segments["lon"].to_numpy() + 180) % 360) - 180
    H, _ = np.histogramdd(np.column_stack([segments["alt"].to_numpy(), segments["lat"].to_numpy(), lon]),
                          bins=(z_e, lat_e, lon_e), weights=segments["fuel"].to_numpy())
    return H, lon_e, lat_e, z_e


def cell_area_km2(lat_e, dlon_deg):
    """Area (km2) of a lat-lon cell in each latitude band: R^2 dlon (sin lat2 - sin lat1)."""
    return (C.R_EARTH_KM ** 2 * np.radians(dlon_deg)
            * (np.sin(np.radians(lat_e[1:])) - np.sin(np.radians(lat_e[:-1]))))


def save_fuel_grid(path, fuel3d, lon_e, lat_e, z_e, description):
    """Write the 3-D fuel grid to netCDF."""
    import xarray as xr
    ds = xr.Dataset(
        {"fuel_burn": (("altitude", "lat", "lon"), fuel3d.astype("float32"),
                       {"units": "kg yr-1", "description": description})},
        coords={"lon": 0.5 * (lon_e[1:] + lon_e[:-1]), "lat": 0.5 * (lat_e[1:] + lat_e[:-1]),
                "altitude": 0.5 * (z_e[1:] + z_e[:-1])})
    ds["altitude"].attrs["units"] = "m"
    ds.to_netcdf(path)