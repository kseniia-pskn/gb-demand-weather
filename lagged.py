"""Post hoc stress test of the one-day results, with access to revised load histories.
Use lags 48, 168 and 336 UTC hours. The longest lag determines the initial exclusion.
Never use these lags in comparisons at 3- or 7-day weather offsets.
"""

from extend import bs
from fit import O, Ridge, StandardScaler, itertools, model, np, pd, x

z = pd.concat([x, pd.read_csv("extension.csv", index_col=0, parse_dates=True)])
assert z.index.equals(
    pd.date_range("2019-01-01", "2026-10-01", tz="UTC", freq="h", inclusive="left")
)
ts = z.index.tz_convert("Europe/London")
Y = z.index.year.to_numpy()
hod = ts.hour.to_numpy()
s = (
    2
    * np.pi
    * (ts.dayofyear.to_numpy() - 1 + hod / 24)
    / np.where(ts.is_leap_year, 366, 365)
)
lags = np.column_stack([z.ND.shift(i).to_numpy() for i in (48, 168, 336)])


def build(mask, tt):
    h = hod[mask]
    t = z[tt].to_numpy()[mask, None]
    temp = np.column_stack([t, np.maximum(0, t - np.arange(0, 26, 5))])
    hol = z[["england-and-wales", "scotland"]].to_numpy()[mask]
    a = np.column_stack([np.eye(168)[ts.dayofweek.to_numpy()[mask] * 24 + h], hol])
    cyc2 = np.column_stack([f(i * s[mask]) for i in [1, 2] for f in [np.cos, np.sin]])
    X = np.column_stack(
        [a, cyc2, np.flatnonzero(mask) / 8766, temp]
        + [temp * (h[:, None] // 6 == b) for b in range(4)]
        + [lags[mask]]
    )
    assert np.isfinite(X).all()
    return X


def scaled(A, others):
    ss = StandardScaler().fit(A[:, 170:])
    return [
        np.column_stack([i[:, :170], ss.transform(i[:, 170:])]) for i in [A] + others
    ]


if __name__ == "__main__":
    tr = (Y < 2024) & np.isfinite(lags).all(1)
    val = (Y == 2024) & z.eligible.eq(True).to_numpy()
    refit = (Y <= 2024) & np.isfinite(lags).all(1)
    test = Y >= 2025
    y = z.ND.to_numpy()
    A = build(tr, "ERA5")
    B = build(val, "F1")
    a, b = scaled(A, [B])

    def mae(v):
        return np.mean(np.abs(y[val] - v))

    rg = [
        (mae(Ridge(alpha=j, solver="cholesky").fit(a, y[tr]).predict(b)), -j)
        for j in [0.1, 1, 10, 100, 1000]
    ]
    hg = []
    for l, d in itertools.product([15, 31], [10, 0]):
        h = model(300, l, d).fit(A, y[tr])
        for i, v in enumerate(h.staged_predict(B), 1):
            if i in (100, 300):
                hg.append((mae(v), i, l, -d))
    pd.DataFrame(
        [("ridge", -j, None, None, None, v) for v, j in rg]
        + [("boost", None, i, l, -d, v) for v, i, l, d in hg],
        columns=["model", "alpha", "iterations", "leaves", "L2", "validation_MAE"],
    ).to_csv(O / "lagged_grid.csv", index=False)
    _, i, l, d = min(hg)
    alpha = -min(rg)[1]
    print("chosen", alpha, i, l, -d)
    A = build(refit, "ERA5")
    B = [build(test, k) for k in ("ERA5", "F1")]
    a, *b = scaled(A, B)
    R = Ridge(alpha=alpha, solver="cholesky").fit(a, y[refit])
    H = model(i, l, -d).fit(A, y[refit])
    P = pd.DataFrame(index=z.index[test])
    P["ND"] = y[test]
    for j, k in enumerate(["ERA5", "F1"]):
        P["ridge_" + k] = R.predict(b[j])
        P["boost_" + k] = H.predict(B[j])
    P.to_csv(
        O / "lagged_predictions.csv.gz",
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )
    rows = []
    q = x.loc["2019":"2023", "ND"].quantile(0.9)
    for period, p in [
        ("2025", P.loc["2025"]),
        ("JanSep25", P.loc["2025-01":"2025-09"]),
        ("JanSep26", P.loc["2026"]),
    ]:
        e = p.sub(p.ND, axis=0).abs()
        diff = e.boost_F1 - e.ridge_F1
        for m in ["ridge", "boost"]:
            k = m + "_F1"
            r = m + "_ERA5"
            c = e[k] - e[r]
            u = (p[k] - p[r]).abs()
            rows.append(
                [
                    period,
                    len(p),
                    m,
                    e[k].mean(),
                    e[r].mean(),
                    c.mean(),
                    *bs(c),
                    c.abs().mean(),
                    u.mean(),
                    (u >= 1000).sum(),
                    ((p[k] >= q) != (p[r] >= q)).sum(),
                    diff.mean(),
                    *bs(diff),
                ]
            )
    D = pd.DataFrame(
        rows,
        columns="period n model F1 ERA5 net low high gross displacement n_ge1000 switches boost_minus_ridge lowBR highBR".split(),
    )
    print(D.round(2).to_string(index=False))
    D.to_csv(O / "lagged_scores.csv", index=False)
