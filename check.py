"""Recalculate key comparisons directly from hourly predictions and check invariants."""

from pathlib import Path
import numpy as np
import pandas as pd


def check():
    out = Path("out")

    def df(file):
        return pd.read_csv(out / (file + ".csv"))

    def preds(file):
        return pd.read_csv(out / (file + ".csv.gz"), index_col=0, parse_dates=True)

    p = preds("extension_predictions")
    lag = preds("lagged_predictions")
    pre = preds("predictions_2025")
    x = pd.read_csv("hourly.csv", index_col=0, parse_dates=True)
    threshold = x.loc["2019":"2023", "ND"].quantile(0.9)
    assert p.index.equals(
        pd.date_range("2025-01-01", "2026-10-01", freq="h", inclusive="left", tz="UTC")
    )
    assert pre.index.equals(p.loc["2025"].index) and p.index.equals(lag.index)
    assert p.ND.equals(lag.ND) and pre.ND.equals(p.loc["2025"].ND)
    assert (df("coverage").iloc[-12:].frac == 1).all()
    assert len(df("demand_audit")) == 7
    for col in ["boost_F1", "ridge_F1", "boost_ERA5", "ridge_ERA5"]:
        np.testing.assert_allclose(pre[col], p.loc["2025", col], atol=1e-5, rtol=0)
    match = df("bootstrap").query(
        "contrast == 'boost-ridge_F1' and block == 7 and regime == 'base'"
    )
    assert len(match) == 1
    hourly = (pre.boost_F1 - pre.ND).abs() - (pre.ridge_F1 - pre.ND).abs()
    np.testing.assert_allclose(hourly.mean(), match.delta.iloc[0], atol=1e-5)
    print(
        "Primary difference in MAE (boosting minus ridge), MW:", round(hourly.mean(), 3)
    )
    for line in df("substitution").itertuples():
        pick = {
            "2025": p.loc["2025"],
            "JanSep25": p.loc["2025-01":"2025-09"],
            "JanSep26": p.loc["2026"],
        }[line.period]
        f = pick[line.model + "_" + line.offset]
        r = pick[line.model + "_ERA5"]
        diff = (f - pick.ND).abs() - (r - pick.ND).abs()
        np.testing.assert_allclose(
            [
                diff.mean(),
                diff.abs().mean(),
                (f - r).abs().mean(),
                line.worse - line.better,
                line.worse + line.better,
            ],
            [line.net, line.gross, line.abs_shift, line.net, line.gross],
            atol=1e-5,
        )
        assert (diff.abs() <= (f - r).abs() + 1e-6).all() and len(pick) == line.n
        assert ((r >= threshold) != (f >= threshold)).sum() == line.switches
        assert ((f - r).abs() >= 1000).sum() == line.shift_ge_1000
    for line in df("threshold").itertuples():
        assert line.hits + line.misses == line.high
        assert (
            line.hits + line.misses + line.correct_reject + line.false_alarm == line.n
        )
    for line in df("lagged_scores").itertuples():
        sl = {
            "2025": lag.loc["2025"],
            "JanSep25": lag.loc["2025-01":"2025-09"],
            "JanSep26": lag.loc["2026"],
        }[line.period]
        np.testing.assert_allclose(
            (sl[line.model + "_F1"] - sl.ND).abs().mean(), line.F1, atol=1e-5
        )
    print("Hourly alignment, paired errors, substitutions and alert counts passed.")


if __name__ == "__main__":
    check()
