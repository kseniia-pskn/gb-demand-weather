"""Run all prespecified models. Only validation data enter selection."""

import os

for k in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from audit import read

O = Path("out")
O.mkdir(exist_ok=True)
x = pd.read_csv("hourly.csv", index_col="utc", parse_dates=True)
yr = x.index.year.to_numpy()
T = x.index.tz_convert("Europe/London")
how = T.dayofweek * 24 + T.hour
annual = (
    2
    * np.pi
    * (T.dayofyear.to_numpy() - 1 + T.hour.to_numpy() / 24)
    / np.where(T.is_leap_year, 366, 365)
)
ind = np.column_stack([np.eye(168)[how], x[["england-and-wales", "scotland"]]])
cyc = np.column_stack([f(i * annual) for i in [1, 2] for f in [np.cos, np.sin]])
cyct = np.column_stack([cyc, np.arange(len(x)) / 8766])
regimes = ["base", "no2020_21", "median", "no_trend", "alt_ND"]


def model(n, leaf, l2):
    return HGB(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=n,
        max_leaf_nodes=leaf,
        min_samples_leaf=100,
        l2_regularization=l2,
        early_stopping=False,
        categorical_features=None,
        max_bins=255,
        random_state=20261208,
    )


def job(pair):
    reg, weather = pair
    st = time.time()
    y = x.ND.to_numpy().copy()
    if reg == "alt_ND":
        for year in (2019, 2020):
            y[yr == year] = (
                read("raw/check_%s.csv" % year, year).ND.resample("h").mean().to_numpy()
            )
    isdev = yr <= 2023
    refit = yr <= 2024
    if reg == "no2020_21":
        isdev &= ~np.isin(yr, [2020, 2021])
        refit &= ~np.isin(yr, [2020, 2021])
    val = (yr == 2024) & x.eligible.to_numpy()
    test = (yr == 2025) & x.eligible.to_numpy()
    assert not (test & refit).any() and val.sum() == 8196 and test.sum() == 8760
    suffix = "_med" if reg == "median" else ""

    def design(mask, term):
        c = cyc[mask] if reg == "no_trend" else cyct[mask]
        if weather:
            t = x[term + suffix].to_numpy()[mask, None]
            z = np.column_stack([t, np.maximum(0, t - np.arange(0, 26, 5))])
            c = np.column_stack(
                [c, z]
                + [z * (T.hour.to_numpy()[mask, None] // 6 == b) for b in range(4)]
            )
        assert np.isfinite(c).all()
        return np.column_stack([ind[mask], c])

    def scale(A, others):
        n = ind.shape[1]
        ss = StandardScaler().fit(A[:, n:])
        return [
            np.column_stack([a[:, :n], ss.transform(a[:, n:])]) for a in [A] + others
        ]

    A = design(isdev, "ERA5")
    B = design(val, "F1")
    a, b = scale(A, [B])

    def loss(p):
        return float(np.mean(np.abs(y[val] - p)))

    rows = []
    ra = []
    hg = []
    for alpha in (0.1, 1, 10, 100, 1000):
        score = loss(Ridge(alpha=alpha, solver="cholesky").fit(a, y[isdev]).predict(b))
        rows.append(dict(family="ridge", alpha=alpha, mae=score))
        ra.append((score, -alpha))
    del a, b
    for leaf, l2 in itertools.product([15, 31], [10, 0]):
        h = model(300, leaf, l2).fit(A, y[isdev])
        for n, pred in enumerate(h.staged_predict(B), 1):
            if n in [100, 300]:
                score = loss(pred)
                hg.append((score, n, leaf, -l2))
                rows.append(
                    dict(family="boost", iterations=n, leaves=leaf, l2=l2, mae=score)
                )
        print(reg, weather, leaf, l2, round(time.time() - st, 1), flush=True)
    del A, B, h
    best = -min(ra)[1]
    _, n, leaf, neg = min(hg)
    name = reg + ("_weather" if weather else "_calendar")
    pd.DataFrame(rows).to_csv(O / ("grid_" + name + ".csv"), index=False)
    pdct = dict(
        alpha=best,
        n=n,
        leaf=leaf,
        l2=-neg,
        fit=int(sum(isdev)),
        refit=int(sum(refit)),
        val=int(val.sum()),
        test=int(sum(test)),
        ridge_val=min(ra)[0],
        boost_val=min(hg)[0],
    )
    (O / ("choice_" + name + ".json")).write_text(json.dumps(pdct))
    # The selected estimators are refitted before any test errors are evaluated.
    A = design(refit, "ERA5")
    terms = ["ERA5", "F1", "F3", "F7"] if weather else ["calendar"]
    Bs = [design(test, s) for s in terms]
    a, *bs = scale(A, Bs)
    R = Ridge(alpha=best, solver="cholesky").fit(a, y[refit])
    H = model(n, leaf, -neg).fit(A, y[refit])
    p = {}
    for key, sb, bb in zip(terms, bs, Bs):
        p["ridge_" + key] = R.predict(sb)
        p["boost_" + key] = H.predict(bb)
    pd.DataFrame(p, index=x.index[test]).to_csv(O / ("pred_" + name + ".csv"))
    print("finished", name, pdct, round(time.time() - st, 1), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 2))) as pool:
        list(
            pool.map(
                job,
                [
                    (reg, w)
                    for reg in regimes
                    for w in [True, False]
                    if not (reg == "median" and not w)
                ],
            )
        )
