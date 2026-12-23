"""Audit full half-hour UTC coverage before modelling. All dates are interval starts."""

import json
from pathlib import Path

import pandas as pd

from locations import cities

R = Path("raw")
O = Path("out")
O.mkdir(exist_ok=True)


def read(f, y):
    d = f if isinstance(f, pd.DataFrame) else pd.read_csv(f)
    dates = pd.to_datetime(
        d.SETTLEMENT_DATE.astype(str),
        format="%Y-%m-%d"
        if d.SETTLEMENT_DATE.iloc[0][4] == "-"
        else "%d-%b-%y"
        if len(d.SETTLEMENT_DATE.iloc[0]) == 9
        else "%d-%b-%Y",
    )
    assert dates.dt.year.eq(y).all()
    ts = dates.dt.tz_localize("Europe/London").dt.tz_convert("UTC") + pd.to_timedelta(
        30 * (d.SETTLEMENT_PERIOD - 1), unit="m"
    )
    assert ts.dt.tz_convert("Europe/London").dt.date.eq(dates.dt.date).all()
    d = d.set_index(ts).sort_index()[
        ["ND", "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION"]
    ]
    assert d.index.equals(
        pd.date_range(
            f"{y}-01-01", f"{y + 1}-01-01", tz="UTC", freq="30min", inclusive="left"
        )
    )
    assert d.ND.between(1000, 100000).all()
    return d


def prepare():
    data = []
    checks = []
    b = pd.read_csv(next(R.glob("mirror8_*.csv")), low_memory=False)
    for y in range(2019, 2026):
        if y < 2021:
            d = read(b[b.YEAR.eq(y)], y)
            a = read(R / f"check_{y}.csv", y)
        else:
            d = read(R / f"mirror0_demanddata_{y}.csv", y)
            a = (
                read(b[b.YEAR.eq(y)], y)
                if y < 2025
                else read(R / "mirror15_demanddata_2025.csv", y)
            )
        checks.append(
            dict(
                year=y,
                half_hours=len(d),
                ND_mismatch=int((d.ND != a.ND).sum()),
                max_abs_diff=float((d.ND - a.ND).abs().max()),
                duplicate=int(d.index.duplicated().sum()),
                days46=int(
                    (
                        d.groupby(d.index.tz_convert("Europe/London").date).size() == 46
                    ).sum()
                ),
                days50=int(
                    (
                        d.groupby(d.index.tz_convert("Europe/London").date).size() == 50
                    ).sum()
                ),
            )
        )
        data.append(d)
    print(pd.DataFrame(checks))
    pd.DataFrame(checks).to_csv(O / "demand_audit.csv", index=False)
    d = pd.concat(data)
    x = d.resample("h").mean()
    assert len(x) == 61368
    details = []
    blocks = {}
    for mod, y0 in [("era5", 2019), ("gfs_global", 2024)]:
        for c in cities:
            m = json.load(open(R / f"{mod}_{c}.json"))
            f = pd.DataFrame(m["hourly"])
            f.index = pd.to_datetime(f.pop("time"), utc=True)
            assert (
                f.index.equals(x.loc[str(y0) :].index) and m["utc_offset_seconds"] == 0
            )
            for key, s in f.items():
                assert (
                    m["hourly_units"][key] == "°C" and s.dropna().between(-60, 60).all()
                )
                v = "ERA5" if mod == "era5" else "F" + key[-1]
                details.append(
                    [
                        c,
                        v,
                        *cities[c],
                        m["latitude"],
                        m["longitude"],
                        m["elevation"],
                        s.first_valid_index(),
                        s.last_valid_index(),
                        len(s),
                        s.isna().sum(),
                        s.min(),
                        s.max(),
                    ]
                )
                blocks.setdefault(v, []).append(s.rename(c))
    pd.DataFrame(
        details,
        columns="city input lat lon grid_lat grid_lon grid_elev first last n missing min_C max_C".split(),
    ).to_csv(O / "weather_audit.csv", index=False)
    for v, ss in blocks.items():
        b = pd.concat(ss, axis=1)
        assert b.shape[1] == 8
        x[v] = b.mean(axis=1, skipna=False)
        x[v + "_med"] = b.median(axis=1, skipna=False)
    x["eligible"] = x[["ND", "ERA5", "F1", "F3", "F7"]].notna().all(axis=1)
    cov = x.loc["2024":].resample("MS")[["ND", "ERA5", "F1", "F3", "F7"]].count()
    cov["n"] = x.loc["2024":].resample("MS").eligible.sum()
    cov["frac"] = cov.n / (cov.index.daysinmonth * 24)
    print(cov.iloc[[0, 1, 12, 23]])
    cov.to_csv(O / "coverage.csv")
    assert cov.loc["2025"].frac.min() >= 0.9
    h = json.load(open(R / "holidays.json"))
    ext = {
        "england-and-wales": "2019-01-01 2019-04-19 2019-04-22 2019-05-06 2019-05-27 2019-08-26 2019-12-25 2019-12-26 2020-01-01 2020-04-10 2020-04-13 2020-05-08 2020-05-25 2020-08-31 2020-12-25 2020-12-28",
        "scotland": "2019-01-01 2019-01-02 2019-04-19 2019-05-06 2019-05-27 2019-08-05 2019-12-02 2019-12-25 2019-12-26 2020-01-01 2020-01-02 2020-04-10 2020-05-08 2020-05-25 2020-08-03 2020-11-30 2020-12-25 2020-12-28",
    }
    for k in ext:
        days = set(ext[k].split() + [e["date"] for e in h[k]["events"]])
        x[k] = (
            x.index.tz_convert("Europe/London")
            .strftime("%Y-%m-%d")
            .isin(days)
            .astype(int)
        )
    x.to_csv("hourly.csv", index_label="utc", float_format="%.8g")
    print("Eligible", x.groupby(x.index.year).eligible.sum())


if __name__ == "__main__":
    prepare()
