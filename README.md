# QAEI 2026 – Legacy airline impact assessment

Climate and air-quality impact of one year of the Legacy airline from the QAEI 2026 coursework: Airbus A321neo with 2 × Pratt & Whitney PW1100G, London Heathrow ↔ Boston, one round trip per day (730.5 flights a year), 80 % load factor. Data name: ATLANTIC.

## Run

```bash
conda env create -f environment.yml
conda activate qaei
python3 main.py path/to/data
```

`path/to/data` holds `GC_Output/` and `QAEI_Contrails/`. The run takes about 80 s and writes
`Results_Basic/` (basic methods, Tutorials 1–4) and `Results_Advanced/` (advanced Set 1:
Poll-Schumann + BFFM2 + MEEM2 with Monte Carlo; Sets 2–4 basic). Each holds `numerical.dat`
(BAU, SAF and SAF−BAU blocks), `Fuelburn.png`, `Ozone.png`, `PM.png` and `fuelburn_3d.nc`.
`--mc-samples 0` skips the Monte Carlo.
`--saf-blend F` sets the SAF fraction of the fuel in the SAF scenario (0 < F <= 1, default 1 = the
spec's full switch). Every SAF effect scales linearly with F (contrails by the same power law).
`Results_Basic/numerical.dat` always has a `[SAF blend sweep]` table for 2, 10, 25, 50 and 100 %.
It also has a `[Regulatory minimum SAF: UK SAF Mandate]` block: the 2025 (2 %) and 2030 (10 %)
obligations applied to LHR uplift only (half the fuel), set in `config.py` (`SAF_UK_MANDATE`, `SAF_UK_UPLIFT_SHARE`).


## Data

The input data are not included in this repository. Use the QAEI 2026 coursework input
data from CANVAS / Google Drive and pass its top folder as `path/to/data`:

    path/to/data/
    ├── GC_Output/        GEOS-Chem outputs, population, C48 grid
    ├── QAEI_Contrails/   ATLANTIC_01.npz … ATLANTIC_12.npz
    └── Emissions/        (not read; the airline's emissions are computed in the code)


## Files

| File | Set | Tutorial routines |
|---|---|---|
| `config.py` | all | every constant, with the slide it came from |
| `emissions.py` | 1 | `calc_LTO`, `cruise_mission`, `cruise_fuel`, `NOx_EI`, `nvPM_EI`, `calc_waypoints` + Poll-Schumann, Monte Carlo, gridding |
| `composition.py` | 2 | `calc_burden`, `calc_column`, `calc_exposure` |
| `contrails.py` | 3 | annual EF, % warming / cooling |
| `impact.py` | 4 | `aggregate_co2e`, `pm25_to_morts`, `o3_to_morts`, `calc_us_vsl`, `co2e_to_usd`, `deaths_to_usd` |
| `cubed_sphere.py` | – | C48 grid and the Appendix C map function |
| `plotting.py` | – | the three maps |
| `main.py` | – | runs everything |
