"""Exploratory diagnostics after both evaluations. No model selection."""

from extend import O, bs, np, pd, x

P = pd.read_csv(O / "extension_predictions.csv.gz", index_col=0, parse_dates=True)
threshold = x.loc["2019":"2023", "ND"].quantile(0.9)
contrasts = []
gross = []
screen = []
for period, p in [
    ("2025", P.loc["2025"]),
    ("JanSep25", P.loc["2025-01":"2025-09"]),
    ("JanSep26", P.loc["2026"]),
]:
    loss = p.sub(p.ND, axis=0).abs()
    high = p.ND >= threshold
    for model in ["boost", "ridge", "interaction"]:
        for h in ("F1", "F3", "F7"):
            key = model + "_" + h
            ref = model + "_ERA5"
            change = loss[key] - loss[ref]
            w = p[key] - p[ref]
            worse = change.clip(lower=0)
            better = (-change).clip(lower=0)
            assert np.isclose(worse.mean() - better.mean(), change.mean())
            gross.append(
                [
                    period,
                    model,
                    h,
                    len(p),
                    change.mean(),
                    *bs(change),
                    worse.mean(),
                    better.mean(),
                    change.abs().mean(),
                    *bs(change.abs()),
                    w.abs().mean(),
                    *bs(w.abs()),
                    (w.abs() >= 1000).sum(),
                    (change > 0).sum(),
                    (change < 0).sum(),
                    ((p[key] >= threshold) != (p[ref] >= threshold)).sum(),
                    int(high.sum()),
                    change[high].mean(),
                    worse[high].mean(),
                    better[high].mean(),
                ]
            )
        for term in ("ERA5", "F1", "F3", "F7"):
            alert = p[model + "_" + term] >= threshold
            screen.append(
                [
                    period,
                    model,
                    term,
                    len(p),
                    high.sum(),
                    (high & alert).sum(),
                    (high & ~alert).sum(),
                    (~high & alert).sum(),
                    (~high & ~alert).sum(),
                ]
            )
    for a, b in [("F7", "F1"), ("F7", "ERA5"), ("F1", "ERA5")]:

        def D(m):
            return loss[m + "_" + a] - loss[m + "_" + b]

        for c in ["ridge", "interaction"]:
            diff = D("boost") - D(c)
            contrasts.append(
                [
                    period,
                    a,
                    b,
                    c,
                    D("boost").mean(),
                    D(c).mean(),
                    diff.mean(),
                    *bs(diff),
                ]
            )
for k, cols, L in [
    (
        "direct_contrasts",
        "period first second comparator boosting comparator_delta diff low high",
        contrasts,
    ),
    (
        "substitution",
        "period model offset n net low high worse better gross gross_lo gross_hi abs_shift shift_lo shift_hi shift_ge_1000 worse_n better_n switches high_n high_net high_worse high_better",
        gross,
    ),
    (
        "threshold",
        "period model input n high hits misses false_alarm correct_reject",
        screen,
    ),
]:
    D = pd.DataFrame(L, columns=cols.split())
    D.to_csv(O / (k + ".csv"), index=False)
    print(D.loc[D.period != "JanSep25"].round(2).to_string(index=False))
