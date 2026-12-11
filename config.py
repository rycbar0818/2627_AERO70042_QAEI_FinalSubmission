"""
config.py - all code and sub-code configuration / package requirements in one place.

Airline: "Legacy" scenario of the 2026 QAEI coursework
    Airbus A321neo, 2 x Pratt & Whitney PW1100G, London Heathrow <-> Boston Logan, one round trip per day, 
    80 % load factor, QAEI data name "ATLANTIC".
"""

import numpy as np

# =============================================================================
# Route and schedule
# =============================================================================
DATA_NAME = "ATLANTIC"


def _dms(d, m, s, hemi):
    """Degrees-minutes-seconds to signed decimal degrees."""
    v = d + m / 60 + s / 3600
    return -v if hemi in "SW" else v


# Airport coordinates
ORIGIN = {"code": "LHR", "lat": _dms(51, 28, 39, "N"), "lon": _dms(0, 27, 41, "W")}
DESTINATION = {"code": "BOS", "lat": _dms(42, 21, 47, "N"), "lon": _dms(71, 0, 23, "W")}

DAYS_PER_YEAR = 365.25
ROUND_TRIPS_PER_DAY = 1                 # spec: one round trip per day
FLIGHTS_PER_YEAR = 2 * ROUND_TRIPS_PER_DAY * DAYS_PER_YEAR   # 730.5 one-way flights
LOAD_FACTOR = 0.80                      # spec, Legacy airline
R_EARTH_KM = 6371.0                     # mean Earth radius

# =============================================================================
# Aircraft: Airbus A321neo
# =============================================================================
AIRCRAFT_TYPE = "A21N"                  # ICAO type code (used by pycontrails)
MTOW_KG = 97_000.0
FUEL_CAPACITY_KG = 26_300.0
CRUISE_MACH = 0.78
CEILING_FT = 40_000
SEATS = 206                             # 16J + 190Y
CRUISE_LD = 20.0                        # estimated cruise L/D
MASS_PER_PAX_KG = 100.0                 # assume 100 kg/pax
# T1 p.7: OEW ~ MTOW - max payload (100 kg x seats) - max fuel
OEW_KG = MTOW_KG - MASS_PER_PAX_KG * SEATS - FUEL_CAPACITY_KG      # 50,100 kg
PAYLOAD_KG = LOAD_FACTOR * SEATS * MASS_PER_PAX_KG                 # 16,480 kg

RESERVE_FUEL_KG = 0.0        # ignore reserve fuel

# Breguet range equation:     m_fuel = m_end * (exp(c * D) - 1),
#                             c = g / (L/D * LHV * eta_overall)
LHV_J_PER_KG = 43.2e6
ETA_OVERALL = 0.30
G0 = 9.80665

# Cruise point for the basic method.
# Given T = -56.5 C (ISA stratosphere), which holds at and above 11 km, so we cruise at FL370 
# (11,278 m, below the 40,000 ft ceiling)。
CRUISE_ALT_M = 37_000 * 0.3048        # FL370 conversion to m

# =============================================================================
# Engine: Pratt & Whitney PW1100G
# PW1130G-JM, TALON X Block-D, ICAO EDB UID 01P22PW165, 147.3 kN
# Mode order everywhere: take-off, climb-out, approach, idle
# =============================================================================
N_ENGINES = 2
ENGINE_UID = "01P22PW165"
ICAO_MODES = ("T/O", "C/O", "App", "Idle")
ICAO_FUEL_FLOW = np.array([1.023, 0.839, 0.279, 0.099])           # kg/s per engine
ICAO_EI_NOX = np.array([28.88, 22.01, 10.79, 5.74])               # g NO2 / kg fuel
ICAO_EI_NVPM_M = np.array([37.7, 31.4, 0.4, 2.7])                 # mg / kg fuel
ICAO_EI_NVPM_N = np.array([3.12e14, 4.01e14, 4.07e13, 3.25e14])   # particles / kg fuel
# Standard ICAO LTO times in mode, minutes: T/O 0.7, C/O 2.2, App 4, taxi/idle 26
LTO_TIMES_S = np.array([0.7, 2.2, 4.0, 26.0]) * 60
# BFFM2 installation correction on the ICAO fuel flows ("nb. installation!"; DuBois & Paynter 2006)
BFFM2_INSTALL_FACTORS = np.array([1.010, 1.013, 1.020, 1.100])
# BFFM2 humidity term H = -19 (q - 0.0063), q in kg water / kg dry air.
CRUISE_SPECIFIC_HUMIDITY = 0.0          # assumed dry air

# =============================================================================
# Fuel and emission indices
# =============================================================================
EI_CO2 = 3.16                           # kg CO2 / kg fuel
EI_H2O = 1.24                           # kg H2O / kg fuel
FUEL_SULPHUR_PPM = 600.0                # typical Jet A (spec limit 3000)
JET_FUEL_PRICE_USD_PER_KG = 0.77        # US EIA, U.S. Gulf Coast kerosene-type jet fuel spot price, 
                                        # 2024 annual mean 2.338 USD/gal / 3.03 kg/gal

# =============================================================================
# SAF scenario (based on number from CW spec)
# =============================================================================
SAF_NVPM_FACTOR = 0.50                  # 50 % fewer particles
SAF_NOX_FACTOR = 0.95                   # 5 % less NOx
SAF_PRICE_FACTOR = 2.0                  # costs twice as much
SAF_SULPHUR_FREE = True                 # SOx -> 0
SAF_CO2_FACTOR = 1.0                    # spec gives no CO2 change: combustion CO2 unchanged

# Assume SAF is full switch (1.0): Blend fraction of SAF in the fuel (0 = all jet fuel, 1 = all SAF)
SAF_BLEND = 1.0                         # main SAF scenario (main.py --saf-blend overrides)
SAF_BLEND_SWEEP = [0.02, 0.10, 0.25, 0.50, 1.00]   # extra table in numerical.dat

## Set 4 sensitivity study: Regulatory minimum SAF
# The UK SAF Mandate obliges 2 % of UK jet fuel to be SAF in 2025, rising linearly to 10 % in 2030 and 
# 22 % in 2040 (DfT; IEA policy database).
# ReFuelEU Aviation sets the same 2 % in 2025 and 6 % in 2030, but only at EU airports, and the US has no mandate. 
# The UK mandate covers fuel supplied in the UK, so only the LHR -> BOS flights (half of all flights, half of the fuel) carry the blend:
#   airline blend = UK obligation x share of fuel uplifted at LHR.
SAF_UK_MANDATE = {2025: 0.02, 2030: 0.10}           # obligation, fraction of fuel
SAF_UK_UPLIFT_SHARE = 0.5                           # LHR departures / all flights
# Fewer soot particles -> fewer, larger ice crystals -> weaker contrails.
# contrail EF scales as (particle ratio) ** gamma, with
# gamma = ln(0.5)/ln(0.2) = 0.43 from Burkhardt et al. (2018), where an 80 % cut in ice number cut contrail-cirrus RF by 50 %. 
# A 50 % particle cut -> EF x 0.74.
CONTRAIL_ICE_GAMMA = np.log(0.5) / np.log(0.2)

# =============================================================================
# Composition
# =============================================================================
GC_REFERENCE_NOX_KG = 28.1e6            # each GEOS-Chem run = 28.1 Gg NOx (NO2 basis) per year
M_AIR = 28.97e-3                        # kg/mol
M_O3 = 48.0e-3                          # kg/mol
DU_MOL_PER_M2 = 4.4615e-4               # 1 Dobson unit in mol/m2

# Files looked for in path/to/data/GC_Output (multiple versions downloaded throughout the course duration)
GC_CASE_FILES = ["atlantic_data_v2.npz", "ATLANTIC.npz", "atlantic_data.npz"]
GC_BASELINE_FILES = ["base_data_v2.npz", "baseline_data_v2.npz", "baseline.npz", "BASELINE.npz", "baseline_data.npz"]

GC_INFERRED_BASELINE = "eur_data_v2.npz"
GC_POP_FILE = "Population_2015_c48.nc"

# =============================================================================
# Climate
# =============================================================================
GWP100_NOX = 34.7                       # kg CO2-eq per kg NOx (NO2 basis), Lee et al. (2021)
# Contrails (Teoh et al. 2020):
#   GWP-equivalent kg CO2 = EF * (ERF/RF) / (AGWP100_CO2 * A_earth * seconds per year)
CONTRAIL_ERF_RF = 0.42                  # efficacy (ERF/RF) of contrail cirrus
AGWP100_CO2 = 8.8e-14                   # W m-2 yr per kg CO2
EARTH_AREA_M2 = 5.1e14
SECONDS_PER_YEAR = 365.25 * 24 * 3600
EF_PER_KG_CO2_J = AGWP100_CO2 * EARTH_AREA_M2 * SECONDS_PER_YEAR   # 1.416e9 J per kg CO2

# =============================================================================
# Health
#   deaths = P30+ * y0 * (exp(beta * dX) - 1),  dX = population-weighted change
# =============================================================================
WORLD_POPULATION = 8.2e9
FRAC_30PLUS = 0.65
POP_30PLUS = WORLD_POPULATION * FRAC_30PLUS          # 5.3e9
# PM2.5, all-cause mortality age 30+: EPA, 1 % per 1 ug/m3 (RR = 1.01)
PM_BETA = np.log(1.01)                  # per ug/m3
PM_Y0 = 0.007                           # all-cause mortality rate, 30+ (0.7 % per year)
# Ozone, respiratory mortality: 14 % per 10 ppbv (Jerrett et al. 2009, T4 p.7)
O3_BETA = np.log(1.14) / 10.0           # per ppbv
O3_Y0 = 490e-6                          # ~490 respiratory deaths per million per year

# =============================================================================
# Valuation  - all values in 2024 US dollars (tutorial 4)
# =============================================================================
VSL_US_2006 = 7.4e6                     # US EPA, USD2006
VSL_DEFLATOR_RATIO = 1.494              # D_2024 / D_2006, GDP implicit price deflator (FRED GDPDEF: 125.58 / 84.07)
VSL_GDP_PC_RATIO = 1.251                # G_2024 / G_2006, real GDP per capita (FRED A939RX0Q048SBEA, annual means of quarterly data: 68,789 / 54,994)
VSL_INCOME_ELASTICITY = 0.7             # US EPA
SCC_USD_PER_TCO2 = 226.0                # US EPA (2023), USD2024
CURRENCY = "USD2024"
# Sensitivity of the SAF decision to the discount rate: EPA (2023) SC-CO2 for
# 2020 emissions at 2.5 / 2.0 / 1.5 % (USD2020 120/190/340), scaled to USD2024 by 226/190.
SCC_SENSITIVITY = {"2.5%": 120.0 * 226 / 190, "2.0%": 226.0, "1.5%": 340.0 * 226 / 190}

# =============================================================================
# Advanced Set 1: Poll-Schumann trajectory (pycontrails)
# =============================================================================
PROFILE_DT_S = 30.0                     # time step of the simulated trajectory
CLIMB_RATE_FPM = 1_800.0                # mean climb rate
DESCENT_RATE_FPM = 1_800.0              # mean descent rate
CLIMB_TAS_MS = 180.0                    # ~350 kt mean TAS in climb/descent
ADV_CRUISE_FL = 370                     # same level as the basic method
MEAN_ZONAL_WIND_MS = 25.3               # ERA5 2019 annual-mean zonal wind on the LHR-BOS great circle at FL370 (09-18 UTC); along-track 24.5 m/s.
                                        # From validation/era5_route_wind.py

# Monte Carlo for the advanced method's uncertainty
MC_SAMPLES = 500
MC_SEED = 2026
MC_SPREAD = {
    "load_factor_sd": 0.08,             # flight-to-flight load factor
    "cruise_fl_choices": [330, 350, 370, 390],
    "mach_sd": 0.01,
    "wind_sd_ms": 12.0,                 # wide: only one ERA5 year (2019) used
    "ps_fuel_sd": 0.05,                 # Poll-Schumann fuel error ~5 % (Poll & Schumann 2021)
    "ei_nox_sd": 0.10,                  # BFFM2 NOx error ~10 % (DuBois & Paynter 2006)
    "ei_nvpm_log10_sd": 0.20,           # nvPM number EI error (factor ~1.6)
}

# =============================================================================
# Output grid for fuel burn (spec: 1 deg x 1 deg x 100 m)
# =============================================================================
GRID_DLON = 1.0
GRID_DLAT = 1.0
GRID_DZ_M = 100.0
GRID_ZTOP_M = 15_000.0