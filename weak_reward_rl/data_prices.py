import csv
import json
import os
import sys

import numpy as np

FIELDS = ("open", "high", "low", "close", "volume")
WARMUP = 100
N_SELECT = 200


def load(path):
    """{date: (open, high, low, close, volume)} of one chart file, prices adjusted; None if the file has no data."""
    try:
        res = json.load(open(path))["chart"]["result"][0]
        gmt = res["meta"]["gmtoffset"]
        days = [int(np.datetime64(t + gmt, "s").astype("datetime64[D]").astype(str).replace("-", ""))
                for t in res["timestamp"]]
        q = res["indicators"]["quote"][0]
        adj = np.array([np.nan if v is None else v for v in res["indicators"]["adjclose"][0]["adjclose"]], float)
    except (KeyError, TypeError, IndexError, ValueError, json.JSONDecodeError):
        return None
    close = np.array([np.nan if v is None else v for v in q["close"]], float)
    out = {"close": close}
    for k in ("open", "high", "low", "volume"):
        out[k] = np.array([np.nan if v is None else v for v in q[k]], float)
    ratio = adj / close
    for k in ("open", "high", "low", "close"):
        out[k] = out[k] * ratio
    return dict(zip(days, zip(*(out[k] for k in FIELDS))))


def main(src, reference, dst, table):
    dates = np.load(reference)["dates"]
    tickers = sorted(f[:-5] for f in os.listdir(src) if f.endswith(".json"))
    rows, kept = [], {}
    for t in tickers:
        s = load(os.path.join(src, f"{t}.json"))
        if s is None:
            rows.append(dict(ticker=t, status="no data", missing_days=len(dates)))
            continue
        X = np.array([s.get(int(d), (np.nan,) * 5) for d in dates], float)          # (T, 5)
        ok = np.isfinite(X).all(1) & (X[:, :4] > 0).all(1) & (X[:, 4] >= 0)
        missing = int((~ok).sum())
        if missing:
            rows.append(dict(ticker=t, status="incomplete", missing_days=missing))
            continue
        dv = float(np.mean(X[:WARMUP, 3] * X[:WARMUP, 4]))
        kept[t] = X
        rows.append(dict(ticker=t, status="eligible", missing_days=0, warmup_dollar_volume=dv))
    eligible = sorted(kept, key=lambda t: -next(r["warmup_dollar_volume"] for r in rows if r["ticker"] == t))
    chosen = eligible[:N_SELECT]
    rank = {t: i + 1 for i, t in enumerate(eligible)}
    for r in rows:
        r["rank"] = rank.get(r["ticker"], "")
        r["selected"] = int(r["ticker"] in chosen)
    with open(table, "w", newline="") as f:
        w = csv.DictWriter(f, ["ticker", "status", "missing_days", "warmup_dollar_volume", "rank", "selected"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["rank"] == "", r["rank"] if r["rank"] != "" else 0, r["ticker"])))
    X = np.stack([kept[t] for t in chosen], 1)                                       # (T, N, 5)
    np.savez_compressed(dst, dates=dates, tickers=np.array(chosen), **{k: X[..., i] for i, k in enumerate(FIELDS)})
    n_bad = sum(r["status"] == "no data" for r in rows)
    n_inc = sum(r["status"] == "incomplete" for r in rows)
    print(f"{len(tickers)} candidates: {len(eligible)} eligible, {n_inc} incomplete, {n_bad} without data; "
          f"selected the top {len(chosen)} by mean dollar volume over the first {WARMUP} days "
          f"({dates[0]} to {dates[WARMUP - 1]}); {len(dates)} days {dates[0]} to {dates[-1]} -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
