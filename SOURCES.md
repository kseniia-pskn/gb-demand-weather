# Data sources and cache verification

The input configuration records the files used on 23 December 2026. Run from the top-level directory. Source links can change and some providers rate-limit downloads. Check provider terms before reusing or redistributing their data.

## Demand and operational context

**Supported by National Energy SO Open Data.** National Energy System Operator (NESO), [Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data) and [Day Ahead Half Hourly Demand Forecast Performance](https://www.neso.energy/data-portal/day-ahead-half-hourly-demand-forecast-performance). See the [NESO Open Data Licence](https://www.neso.energy/data-portal/neso-open-licence) and the terms attached to each dataset.

The actual files used are public copies pinned by commit in `sources.json`. These are secondary copies of the same national series. Agreement between copies does not certify agreement with every NESO revision.

| Local prefix | Purpose |
| --- | --- |
| mirror8 | Combined archive for 2019–2020 and cross-check for 2021–2024 |
| mirror0 | Annual demand files for 2021–2025 |
| mirror15 | Checks of 2025 and the available part of 2026 through August |
| mirror16 | Actual demand through September 2026 |
| mirror20 | Day-ahead forecast and outturn used for 2025 context |
| check | Alternate 2019 and 2020 files from [UK electricity archive on Kaggle](https://www.kaggle.com/datasets/albertovidalrod/electricity-consumption-uk-20092022/versions/85) |

If Kaggle requires a browser, download version 85 there. Copy only the two members specified in the manifest into `raw/`, renaming them `check_2019.csv` and `check_2020.csv`. Keep the original bytes, including line endings. No login or key should be put into the scripts.

## Weather and calendar

[Open-Meteo](https://open-meteo.com/) provides the [historical weather](https://open-meteo.com/en/docs/historical-weather-api) and [previous runs](https://open-meteo.com/en/docs/previous-runs-api) endpoints. Weather data are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the [provider terms](https://open-meteo.com/en/licence). Upstream sources include NOAA's Global Forecast System and the Copernicus Climate Change Service [ERA5 single-level product](https://doi.org/10.24381/cds.adbb2d47). The analysis averages or takes medians of temperatures retrieved through Open-Meteo. Contains modified Copernicus Climate Change Service information (2026). Neither the European Commission nor ECMWF is responsible for applications of this information.

The calendar uses [GOV.UK bank holidays](https://www.gov.uk/bank-holidays.json) for England and Wales and for Scotland, under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Earlier dates for 2019–2020 are specified in the audit code.

## Checksums

CSV inputs are verified byte for byte with SHA-256. Weather fingerprints cover values, times, units, returned latitude and longitude, and UTC offset. Server timing metadata is excluded. Holiday fingerprints cover only the relevant regions and years. These checks use Python JSON serialisation with sorted keys. The URLs and fingerprints in `sources.json` form the download configuration.

If a checksum differs, preserve the discrepancy and obtain a matching cache for strict replication. A newer dataset is a separate robustness experiment. Do not silently change checksums or assume a new source version will match the original experiment.
