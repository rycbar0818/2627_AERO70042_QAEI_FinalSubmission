# Validation of the advanced method against real A321neo data

`validate_ps.py` checks the Poll-Schumann model used in the advanced Set 1 method against real flights. It is separate from `main.py`, which is not changed.

```bash
cd qaei
python3 validation/validate_ps.py --prc2025 ~/fyp/prc2025data/download --prc2024 ~/fyp/prc2024data/flights

```

This validation part was inspired by my Final Year Project on ADS-B data, and hence data is derived from my fyp folder.

** PRC 2024: Take-off weight and flight time (MAN--JFK)   ||   PRC 2025: ACARS fuel data and ADS-B tracks (LHR--ALA & SIN--PVG)

Output in `validation/Results_Validation/`: `validation.dat` (tables), `validation.png` (two panels), `fuel_intervals.csv` and `fuel_flights.csv` (every compared interval and flight), `tow_model.csv` (model take-off masses) and `tow_flights.csv` (real Manchester–JFK take-off masses).
`python3 validation/validate_ps.py --replot` redraws `validation.png` from these CSV files, without the PRC data.

## Check 1: fuel (PRC 2025, ACARS fuel + ADS-B tracks)

43 A321neo flights on long routes (Almaty ↔ Heathrow 5,624 km, Singapore ↔ Shanghai 3,806 km). Poll-Schumann is run along each real track and its fuel is integrated over each measured fuel interval. Only intervals at least 80 % covered by real ADS-B points are used for the headline (72 cruise intervals, 30 flights): **bias +0.9 %, interval scatter (sd) 11 %**. Load factor 60 % / 100 % moves the bias to −4.5 % / +2.9 %; using ground speed as true airspeed changes it by less than 0.1 points.

## Check 2: take-off mass and time (PRC 2024, Manchester ↔ JFK A321neo, 2022)

The advanced method`s trajectory flown on Manchester ↔ JFK at 80 % load factor gives take-off masses of 92.2 t westbound and 88.2 t eastbound, against real medians of 89.8 t and 88.3 t, and flight times within 2 % of the real medians (with the ERA5 wind of 25.3 m/s).

## ERA5 route wind

`era5_route_wind.py` gives the mean westerly used by the advanced method (`config.MEAN_ZONAL_WIND_MS`): ERA5 2019 on the LHR–BOS great circle at FL370, 09–18 UTC. Annual mean zonal wind 25.3 m/s (along-track 24.5 m/s; summer 18.7, winter 27.5). Output in `Results_Validation/era5_route_wind.dat`. The ERA5 files are not in the repository.