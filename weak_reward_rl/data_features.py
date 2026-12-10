import argparse
import hashlib
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
from universe import DATA_PREFIX, PRICES          # data/sp200_daily.npz (WRR_UNIVERSE)
EXECUTIONS = ("next_open", "close")
FEATURE_NAMES = ("logret_1", "logret_5", "logret_10", "logret_20", "logret_50", "vol_10", "vol_50", "rsi_14",
                 "macd_hist_z50")
RETURN_HORIZONS = (1, 5, 10, 20, 50)
WARMUP = 100
DAYS_PER_YEAR = 252
SPLITS = ("train", "val_select", "val_compare", "test")
BLOCKS = {            # validation years (select, compare) and test years
    "test2018": dict(val=(2016, 2017), test=(2018, 2019)),
    "test2020": dict(val=(2018, 2019), test=(2020, 2021)),
    "test2022": dict(val=(2020, 2021), test=(2022, 2023)),
    "test2024": dict(val=(2022, 2023), test=(2024, 2026)),
}


# ---------------------------------------------------------------------------------------------- prices
def load_price_frame(path=PRICES):
    """Long DataFrame (date, tic, open, high, low, close, volume), as FinRL's data processors produce."""
    d = np.load(path)
    T, N = d["close"].shape
    return pd.DataFrame({"date": pd.to_datetime(np.repeat(d["dates"], N).astype(str), format="%Y%m%d"),
                         "tic": np.tile(d["tickers"], T),
                         **{k: d[k].reshape(-1) for k in ("open", "high", "low", "close", "volume")}})


def wide(df, column, tickers=None):
    """(T, N) array of one column, rows in date order, columns in ticker order."""
    w = df.pivot(index="date", columns="tic", values=column).sort_index()
    return w[list(tickers)] if tickers is not None else w


# ---------------------------------------------------------------------------------------------- features
def compute_features(close):
    """(T, N) adjusted close -> (T, N, 9). Row t uses close[0..t] only (rolling windows end at t; the exponential
    averages are recursive from the first day)."""
    close = np.asarray(close, np.float64)
    p = np.log(close)
    out = []
    for k in RETURN_HORIZONS:
        x = np.full_like(p, np.nan)
        x[k:] = p[k:] - p[:-k]
        out.append(x)
    r = pd.DataFrame(out[0])
    for k in (10, 50):
        out.append((r.rolling(k).std() * np.sqrt(DAYS_PER_YEAR)).to_numpy())
    C = pd.DataFrame(close)
    d = C.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    total = gain + loss
    out.append(((gain - loss) / total.where(total > 0)).fillna(0.0).to_numpy())          # (RSI - 50) / 50
    macd = C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    sd = hist.rolling(50).std()
    out.append(((hist - hist.rolling(50).mean()) / sd.where(sd > 0)).to_numpy())
    return np.stack(out, -1)


# ---------------------------------------------------------------------------------------------- dataset
def build_dataset(df, execution="next_open", warmup=WARMUP):
    """Aligned arrays over the decision days (rows t whose features and holding period are defined)."""
    assert execution in EXECUTIONS
    tickers = sorted(df["tic"].unique(), key=list(df["tic"].unique()).index)       # order of first appearance
    O = wide(df, "open", tickers)
    dates = O.index
    O, C = O.to_numpy(np.float64), wide(df, "close", tickers).to_numpy(np.float64)
    X = compute_features(C)
    T_all, N = C.shape
    ahead = 2 if execution == "next_open" else 1
    t = np.arange(warmup, T_all - ahead)                           # decision days with a full holding period
    ones = np.ones((len(t), 1))
    if execution == "next_open":
        rel = O[t + 2] / O[t + 1]
        hold = C[t + 1] / O[t + 1]
        price_days = np.stack([t + 1, t + 2], 1)                   # days of the two prices of the holding period
    else:
        rel = hold = C[t + 1] / C[t]
        price_days = np.stack([t, t + 1], 1)
    ds = dict(execution=execution, tickers=np.array(tickers), feature_names=np.array(FEATURE_NAMES),
              dates=np.array([int(x.strftime("%Y%m%d")) for x in dates[t]]),
              price_dates=np.array([[int(dates[i].strftime("%Y%m%d")) for i in row] for row in price_days]),
              features=X[t].astype(np.float64),
              price_relatives=np.concatenate([ones, rel], 1),
              holding_relatives=np.concatenate([ones, hold], 1))
    ds["split_index"] = make_splits(ds["price_dates"])
    ds["fingerprint"] = fingerprint(ds)
    return ds


def make_splits(price_dates):
    """{(block, split): (first row, last row)}: rows whose two holding-period prices are inside the period."""
    years = price_dates // 10000
    out = {}
    for name, b in BLOCKS.items():
        v0, v1 = b["val"]
        t0, t1 = b["test"]
        periods = {"train": (0, v0 - 1), "val_select": (v0, v0), "val_compare": (v1, v1), "test": (t0, t1)}
        for split, (y0, y1) in periods.items():
            rows = np.flatnonzero((years[:, 0] >= y0) & (years[:, 1] <= y1))
            assert len(rows) and np.all(np.diff(rows) == 1), (name, split)
            out[(name, split)] = (int(rows[0]), int(rows[-1]))
    return out


def fingerprint(ds):
    h = hashlib.sha256()
    for k in ("features", "price_relatives", "holding_relatives", "dates"):
        h.update(np.ascontiguousarray(ds[k]).tobytes())
    return h.hexdigest()[:16]


def save_dataset(ds, path):
    flat = {k: v for k, v in ds.items() if k != "split_index"}
    keys = sorted(ds["split_index"])
    flat["split_keys"] = np.array([f"{b}/{s}" for b, s in keys])
    flat["split_rows"] = np.array([ds["split_index"][k] for k in keys])
    np.savez_compressed(path, **flat)


def load_dataset(path):
    d = np.load(path)
    ds = {k: d[k] for k in d.files if k not in ("split_keys", "split_rows")}
    ds["execution"], ds["fingerprint"] = str(ds["execution"]), str(ds["fingerprint"])
    ds["split_index"] = {tuple(k.split("/")): (int(a), int(b)) for k, (a, b) in zip(d["split_keys"], d["split_rows"])}
    return ds


def dataset_path(execution):
    return os.path.join(HERE, "data", f"{DATA_PREFIX}_dataset_{execution}.npz")


def get_dataset(execution="next_open", rebuild=False):
    """The cached dataset of one execution timing (built from the universe's price file on first use)."""
    path = dataset_path(execution)
    if rebuild or not os.path.exists(path):
        save_dataset(build_dataset(load_price_frame(), execution), path)
    return load_dataset(path)


# ---------------------------------------------------------------------------------------------- checks
def check_no_lookahead(df, ds, cuts=(150, 1000, 2500, 4000), seed=0):
    """1. Features of day t computed from prices up to t equal those computed from the whole history.
    2. Changing every price after day c changes no feature of a day <= c and no relative of a decision whose
       holding period ends by day c.
    3. Within a block the periods are in time order and share no price day; every holding period is inside its
       period."""
    tickers = list(ds["tickers"])
    C = wide(df, "close", tickers).to_numpy(np.float64)
    full = compute_features(C)
    for c in cuts:
        part = compute_features(C[:c + 1])
        assert np.array_equal(np.isnan(part), np.isnan(full[:c + 1])), f"NaN pattern differs at cut {c}"
        assert np.allclose(part, full[:c + 1], rtol=0, atol=1e-12, equal_nan=True), f"features use data after {c}"
    rng = np.random.default_rng(seed)
    dates = wide(df, "close", tickers).index
    for c in cuts:
        cut_date = dates[c]
        shocked = df.copy()
        late = shocked["date"] > cut_date
        for col in ("open", "high", "low", "close"):
            shocked.loc[late, col] *= rng.uniform(0.5, 1.5, late.sum())
        ds2 = build_dataset(shocked, ds["execution"])
        keep = ds["dates"] <= int(cut_date.strftime("%Y%m%d"))
        assert np.array_equal(ds["features"][keep], ds2["features"][keep]), f"a feature uses prices after {cut_date}"
        done = ds["price_dates"][:, 1] <= int(cut_date.strftime("%Y%m%d"))
        assert np.array_equal(ds["price_relatives"][done], ds2["price_relatives"][done]), "a relative looks ahead"
        assert np.array_equal(ds["holding_relatives"][done], ds2["holding_relatives"][done]), "a relative looks ahead"
    assert np.all(ds["price_dates"][:, 0] > ds["dates"]) if ds["execution"] == "next_open" else \
        np.all(ds["price_dates"][:, 0] == ds["dates"]), "the fill is not after the decision"
    for name in BLOCKS:
        rows = [ds["split_index"][(name, s)] for s in SPLITS]
        for (a0, b0), (a1, b1) in zip(rows, rows[1:]):
            assert ds["price_dates"][b0, 1] < ds["price_dates"][a1, 0], f"{name}: periods share a price day"
    return True


def summary(ds):
    lines = [f"execution {ds['execution']}: {len(ds['dates'])} decision days, {ds['dates'][0]} to {ds['dates'][-1]}; "
             f"features {ds['features'].shape}, price_relatives {ds['price_relatives'].shape}; "
             f"fingerprint {ds['fingerprint']}"]
    for name in BLOCKS:
        parts = []
        for s in SPLITS:
            a, b = ds["split_index"][(name, s)]
            parts.append(f"{s} {ds['dates'][a]}-{ds['dates'][b]} ({b - a + 1})")
        lines.append(f"  {name}: " + "; ".join(parts))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execution", default="next_open", choices=EXECUTIONS)
    args = ap.parse_args()
    df = load_price_frame()
    ds = build_dataset(df, args.execution)
    assert np.isfinite(ds["features"]).all() and np.isfinite(ds["price_relatives"]).all()
    check_no_lookahead(df, ds)
    save_dataset(ds, dataset_path(args.execution))
    print(summary(ds))
    print(f"no-look-ahead checks passed -> {dataset_path(args.execution)}")


if __name__ == "__main__":
    main()
