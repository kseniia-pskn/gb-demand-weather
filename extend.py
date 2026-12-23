"""Post-protocol robustness audit. No use of the 2026 labels for fitting or selection."""

from fit import O, Ridge, StandardScaler, json, model, np, pd, x
from locations import cities


def settle(f, date, sp, fmt):
    return pd.to_datetime(f[date], format=fmt).dt.tz_localize(
        "Europe/London"
    ).dt.tz_convert("UTC") + pd.to_timedelta((f[sp] - 1) * 30, unit="m")


def future():
    f = pd.read_csv("raw/mirror16_demand_2026.csv")
    f = (
        f.set_index(settle(f, "SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "%Y-%m-%d"))
        .sort_index()
        .loc[:"2026-09-30"]
    )
    idx = pd.date_range(
        "2026-01-01", "2026-10-01", freq="30min", inclusive="left", tz="UTC"
    )
    assert (
        f.index.equals(idx)
        and f.FORECAST_ACTUAL_INDICATOR.eq("A").all()
        and f.ND.notna().all()
    )
    a = pd.read_csv("raw/mirror15_demanddataupdate_2026.csv")
    a = a.set_index(settle(a, "SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "%d/%m/%Y"))
    assert a.index.is_unique and a.FORECAST_ACTUAL_INDICATOR.eq("A").all()
    print(
        "ext ND cross-check rows/differences",
        len(a),
        (f.loc[a.index, "ND"] != a.ND).sum(),
    )
    f = f.ND.resample("h").mean().to_frame()
    blocks = {}
    for mod in ["era5", "gfs_global"]:
        for c in cities:
            m = json.load(open("raw/ext_" + mod + "_" + c + ".json"))
            z = pd.DataFrame(m["hourly"])
            z.index = pd.to_datetime(z.pop("time"), utc=True)
            assert z.index.equals(f.index) and m["utc_offset_seconds"] == 0
            for k in z:
                assert m["hourly_units"][k] == "°C"
                blocks.setdefault("ERA5" if mod == "era5" else "F" + k[-1], []).append(
                    z[k]
                )
    for k, ss in blocks.items():
        assert len(ss) == 8
        f[k] = pd.concat(ss, axis=1).mean(axis=1, skipna=False)
    print("missing extension", f.isna().sum())
    h = json.load(open("raw/holidays.json"))
    for k in ["england-and-wales", "scotland"]:
        f[k] = (
            f.index.tz_convert("Europe/London")
            .strftime("%Y-%m-%d")
            .isin([e["date"] for e in h[k]["events"]])
            .astype(int)
        )
    f.to_csv("extension.csv", index_label="utc", float_format="%.8g")


def bs(diff):
    n = len(diff) // 24
    assert n * 24 == len(diff)
    rng = np.random.default_rng(20261207)
    a = rng.integers(0, n, (2000, n))
    reset = rng.random((2000, n)) < 1 / 7
    for j in range(1, n):
        a[:, j] = np.where(reset[:, j], a[:, j], (a[:, j - 1] + 1) % n)
    return np.quantile(np.array(diff).reshape(n, 24).mean(1)[a].mean(1), [0.025, 0.975])


if __name__ == "__main__":
    future()
    z = pd.concat([x, pd.read_csv("extension.csv", index_col=0, parse_dates=True)])
    ts = z.index.tz_convert("Europe/London")
    Y = z.index.year.to_numpy()
    use = Y >= 2025
    tr = Y <= 2023
    final = Y <= 2024
    valid = (Y == 2024) & z.eligible.eq(True).to_numpy()
    assert (
        len(z) == 61368 + 6552
        and z.index.is_monotonic_increasing
        and z.loc["2025":, ["ND", "ERA5", "F1", "F3", "F7"]].notna().all().all()
    )
    tgt = z.ND.to_numpy()
    hod = ts.hour.to_numpy()
    seas = (
        2
        * np.pi
        * (ts.dayofyear.to_numpy() - 1 + hod / 24)
        / np.where(ts.is_leap_year, 366, 365)
    )

    def build(mask, tt, rich=False):
        hours = hod[mask]
        t = z[tt].to_numpy()[mask, None]
        temp = np.column_stack([t, np.maximum(0, t - np.arange(0, 26, 5))])
        hol = z[["england-and-wales", "scotland"]].to_numpy()[mask]
        a = np.column_stack(
            [np.eye(168)[ts.dayofweek.to_numpy()[mask] * 24 + hours], hol]
        )
        cyc2 = np.column_stack(
            [f(i * seas[mask]) for i in [1, 2] for f in [np.cos, np.sin]]
        )
        trend = np.flatnonzero(mask) / 8766
        if not rich:
            return np.column_stack(
                [a, cyc2, trend, temp]
                + [temp * (hours[:, None] // 6 == b) for b in range(4)]
            )
        # allow each local hour its own yearly harmonics, temperature response and holiday effects
        base = np.column_stack([cyc2, temp, hol])
        return np.column_stack(
            [a, trend] + [base * (hours[:, None] == b) for b in range(24)]
        )

    def scaled(xs, rich):
        b = [
            i
            for i in range(170, xs[0].shape[1])
            if not rich or i == 170 or (i - 171) % 13 < 11
        ]
        ss = StandardScaler().fit(xs[0][:, b])
        for v in xs:
            v[:, b] = ss.transform(v[:, b])
        return xs

    a, b = scaled([build(tr, "ERA5", True), build(valid, "F1", True)], True)
    scores = [
        (
            np.mean(
                np.abs(
                    Ridge(alpha=al, solver="cholesky").fit(a, tgt[tr]).predict(b)
                    - tgt[valid]
                )
            ),
            -al,
        )
        for al in [0.1, 1, 10, 100, 1000]
    ]
    print("interaction grid", scores)
    pd.DataFrame(
        [(-al, s) for s, al in scores], columns=["alpha", "validation_mae"]
    ).to_csv(O / "interactions_grid.csv", index=False)
    del a, b
    P = pd.DataFrame(index=z.index[use])
    P["ND"] = tgt[use]
    P["week"] = z.ND.shift(168)[use]
    for rich in [True, False]:
        terms = ["ERA5", "F1", "F3", "F7"]
        A = build(final, "ERA5", rich)
        B = [build(use, k, rich) for k in terms]
        if not rich:
            H = model(300, 31, 10).fit(A, tgt[final])
            for s, u in zip(terms, B):
                P["boost_" + s] = H.predict(u)
        A, *B = scaled([A] + B, rich)
        R = Ridge(alpha=-min(scores)[1] if rich else 10, solver="cholesky").fit(
            A, tgt[final]
        )
        for s, u in zip(terms, B):
            P[("interaction_" if rich else "ridge_") + s] = R.predict(u)
        del A, B
    ref = pd.read_csv(O / "pred_base_weather.csv", index_col=0, parse_dates=True)
    assert np.allclose(P.loc["2025", ref.columns], ref, atol=1e-6, rtol=0)
    g = pd.read_csv("raw/mirror20_neso_day_ahead_forecast_performance.csv")
    g = g.loc[g.Date.str.startswith("2025")].copy()
    g = g.set_index(settle(g, "Date", "Settlement_Period", "%Y-%m-%d")).sort_index()
    assert g.index.equals(
        pd.date_range(
            "2025-01-01", "2026-01-01", freq="30min", inclusive="left", tz="UTC"
        )
    )
    assert g[["Demand_Forecast", "Demand_Outturn"]].notna().all().all()
    P["operator"] = g.Demand_Forecast.resample("h").mean()
    P["operator_outturn"] = g.Demand_Outturn.resample("h").mean()
    P.to_csv(
        O / "extension_predictions.csv.gz",
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        "NESO within-file MAE / ND outturn mismatch",
        (P.operator - P.operator_outturn).abs().mean(),
        (P.ND - P.operator_outturn).abs().mean(),
    )
    rows = []
    for period, p in [
        ("2025", P.loc["2025"]),
        ("JanSep25", P.loc["2025-01":"2025-09"]),
        ("JanSep26", P.loc["2026"]),
    ]:
        loss = p.sub(p.ND, axis=0).abs()
        for k in loss:
            if k in ["ND", "operator_outturn"] or loss[k].isna().any():
                continue
            baseline = (
                k.split("_")[0] + "_ERA5"
                if k.endswith(("_F7", "_F3", "_F1"))
                else "boost_F1"
            )
            delta = loss[k] - loss[baseline]
            lo, hi = bs(delta)
            rows.append(
                [period, len(p), k, loss[k].mean(), baseline, delta.mean(), lo, hi]
            )
        for c in ["ridge_F1", "interaction_F1"]:
            delta = loss.boost_F1 - loss[c]
            lo, hi = bs(delta)
            rows.append(
                [
                    period,
                    len(p),
                    "boost_F1",
                    loss.boost_F1.mean(),
                    c,
                    delta.mean(),
                    lo,
                    hi,
                ]
            )
    a = pd.DataFrame(
        rows,
        columns=["period", "n", "forecast", "MAE", "versus", "delta", "low", "high"],
    )
    a.to_csv(O / "extension_scores.csv", index=False)
    print(a.round(1).to_string(index=False))
