"""Evaluate paired predictions, preserving day order and cross-model dependence."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
from pathlib import Path

import numpy as np
import pandas as pd

O = Path("out")
regimes = ["base", "no2020_21", "median", "no_trend", "alt_ND"]
x = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
q = x.loc["2019":"2023", "ND"].quantile(0.90)
d = x.loc["2025"].copy()
assert len(d) == 8760
d["season"] = np.array(["DJF", "MAM", "JJA", "SON"])[
    (d.index.tz_convert("Europe/London").month % 12) // 3
]
d["peak"] = d.ND >= q


def summary(e):
    return dict(
        n=len(e),
        mae=np.abs(e).mean(),
        rmse=np.sqrt(np.mean(e**2)),
        signed=np.mean(e),
        under=np.maximum(-e, 0).mean(),
    )


def paired_indices(L):
    # stationary bootstrap, circular within-year continuation, geometric block length
    r = np.random.default_rng(20261207)
    a = r.integers(0, 365, (2000, 365))
    start = r.random((2000, 365)) < 1 / L
    for j in range(1, 365):
        a[:, j] = np.where(start[:, j], a[:, j], (a[:, j - 1] + 1) % 365)
    return a


def boot(C, L):
    idx = paired_indices(L)
    counts = C.resample("D").size().to_numpy()
    assert np.all(counts == 24) and not C.isna().any().any()
    daily = C.resample("D").sum().to_numpy()
    weights = np.stack([np.bincount(a, minlength=365) for a in idx], axis=0)
    sims = (weights @ daily) / (weights @ counts)[:, None]
    lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        dict(contrast=C.columns, block=L, delta=C.mean().to_numpy(), low=lo, high=hi)
    )


stats = []
cis = []
runs = []
res = []
wtemp = []
for reg in regimes:
    cal = "base" if reg == "median" else reg
    P = pd.concat(
        [
            pd.read_csv(O / ("pred_" + file + ".csv"), index_col=0, parse_dates=True)
            for file in [cal + "_calendar", reg + "_weather"]
        ],
        axis=1,
    )
    assert P.index.equals(d.index) and not P.isna().any().any() and len(P.columns) == 10
    E = P.sub(d.ND, axis=0)
    A = E.abs()
    C = {}
    for s in ["F1", "F3", "F7", "ERA5", "calendar"]:
        C["boost-ridge_" + s] = A["boost_" + s] - A["ridge_" + s]
    for family in ["boost", "ridge"]:
        for s in ["F1", "F3", "F7", "ERA5"]:
            if s != "ERA5":
                C[family + "_" + s + "-ERA5"] = (
                    A[family + "_" + s] - A[family + "_ERA5"]
                )
            C[family + "_" + s + "-calendar"] = (
                A[family + "_" + s] - A[family + "_calendar"]
            )
    C = pd.DataFrame(C)
    for L in [7, 3, 14] if reg == "base" else [7]:
        cis.append(boot(C, L).assign(regime=reg))
    for tag, mask in [("year", np.ones(len(d), bool)), ("top", d.peak)] + [
        (s, d.season == s) for s in ["DJF", "MAM", "JJA", "SON"]
    ]:
        for col, e in E.items():
            stats.append(
                dict(regime=reg, group=tag, model=col, **summary(e[mask].values))
            )
    for term in ["F1", "F3", "F7"]:
        suff = "_med" if reg == "median" else ""
        for tag, mask in [("year", np.ones(len(d), bool)), ("top", d.peak)] + [
            (s, d.season == s) for s in ["DJF", "MAM", "JJA", "SON"]
        ]:
            if reg in ["base", "median"]:
                wtemp.append(
                    dict(
                        regime=reg,
                        group=tag,
                        offset=term,
                        **summary((d[term + suff] - d["ERA5" + suff])[mask].values),
                    )
                )
    if reg == "base":
        pd.concat([d, P], axis=1).to_csv(
            O / "predictions_2025.csv.gz",
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )
        for col, e in E.items():
            for v in ["EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION"]:
                res.append(
                    dict(
                        model=col,
                        variable=v,
                        pearson_signed=e.corr(d[v]),
                        pearson_absolute=e.abs().corr(d[v]),
                    )
                )
        C.resample("MS").mean().to_csv(O / "monthly_contrasts.csv")
    for kind in ["weather", "calendar"]:
        ident = (cal if kind == "calendar" else reg) + "_" + kind
        runs.append(
            dict(
                regime=reg,
                inputs=kind,
                **json.loads((O / ("choice_" + ident + ".json")).read_text()),
            )
        )
S = pd.DataFrame(stats)
B = pd.concat(cis)
for name, t in [
    ("errors", S),
    ("bootstrap", B),
    ("weather_errors", pd.DataFrame(wtemp)),
    ("selected", pd.DataFrame(runs)),
    ("residuals", pd.DataFrame(res)),
]:
    t.to_csv(O / (name + ".csv"), index=False)
print("q90", q, "n", d.peak.sum())
print(S.query("regime=='base' and group=='year'").round(3).to_string(index=False))
print(
    B.query("(regime=='base' and block==7) or contrast=='boost-ridge_F1'")
    .round(3)
    .to_string(index=False)
)
print(
    S.query("regime=='base' and model in ['boost_F1','ridge_F1']")
    .round(3)
    .to_string(index=False)
)
print(pd.DataFrame(wtemp).query("regime=='base' and group=='year'").round(3))
