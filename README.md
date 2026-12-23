# Electricity demand and weather inputs in Great Britain

How much does a demand forecast move when the temperature input changes? This Python study holds the fitted model and the target hour fixed, substitutes archived weather forecasts for reanalysis, and measures changes in both prediction error and the predictions themselves.

The study uses Great Britain's National Demand, ERA5 reanalysis and archived Global Forecast System temperatures. The repository contains the computation and instructions only. It downloads public inputs into a local cache. No institutional or employer data, API keys or hosted model services are required to run the analysis.

## Reproduce the study

Use a 64-bit Python 3.12 environment. The reference run used Python 3.12.16 on Linux. From a terminal on Linux or macOS:

```sh
git clone https://github.com/kseniia-pskn/gb-demand-weather.git
cd gb-demand-weather
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --check-only
python reproduce.py
```

With Windows PowerShell, use `py -3.12 -m venv .venv` and replace `python` in subsequent commands with `.\.venv\Scripts\python.exe`. Downloading a GitHub ZIP and opening a terminal in the extracted folder also works. A full run fits multiple models on CPU and can take several minutes. Reduce memory usage with `WORKERS=1 python reproduce.py` on Unix. Do not disable Python assertions.

The first command with `--check-only` downloads and verifies the inputs, checks settlement times and weather coverage, then stops before fitting. A full run reuses verified inputs, rebuilds the hourly tables and writes local outputs to `out/`. The runner replaces generated tables on reruns. Use separate folders to compare runs.

If you already have the matching `raw/` directory from a replication archive, run `python reproduce.py --offline` after installing dependencies. No network requests are made in offline mode. For a quick check on a completed run use `python check.py`.

## Review the comparison

1. **Time alignment.** Start with `out/demand_audit.csv`, `out/weather_audit.csv` and `out/coverage.csv`. Confirm that the two British clock changes are handled at the settlement-period level and all test months have full common coverage.
2. **Model selection.** Inspect `out/grid_base_weather.csv` and `out/selected.csv`. The development period is 2019–2023. Tuning uses common valid hours of 2024. Training uses ERA5, validation uses one-day weather where applicable, and the final refit includes 2024. Predictions for 2025 use frozen parameters.
3. **Primary endpoint.** In `out/bootstrap.csv` select regime `base`, block `7`, contrast `boost-ridge_F1`. For an independent calculation, take the hourly absolute errors for `boost_F1` and `ridge_F1` against `ND` in `out/predictions_2025.csv.gz`, subtract ridge from boosting and average. Units are MW. Negative differences favour boosting.
4. **Input substitution.** In the same file compare `boost_F1` with `boost_ERA5`. Calculate the mean change in absolute error, its mean absolute magnitude, and the mean absolute movement in the predicted demand. These are three distinct quantities. See `out/substitution.csv` and `out/threshold.csv`.
5. **Stress tests.** Use `out/extension_scores.csv`, `out/direct_contrasts.csv` and `out/lagged_scores.csv` for the later comparisons. Check both periods separately. Read [the design notes](METHODS.md) before interpreting differences.

For an independent audit, record the commit, Python and package versions, whether all input checks passed, the model configurations selected, and any numerical discrepancies. Keep the audit separate from the source tree.

## Inputs and access

[Source instructions](SOURCES.md) document licensing, mirrors, fingerprints and recovery if a public source changes. The configuration in `sources.json` contains public URLs and input checksums. No observations or model results are stored in this repository.

The analysis is retrospective. Archived offsets do not reconstruct a single daily issue time. Demand histories can include revisions. The operators' information sets are not reproduced here. The code is intended for research and replication.
