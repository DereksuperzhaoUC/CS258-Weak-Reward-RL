import csv
import json
import os
import sys

import numpy as np

NAMES = {"SPY": "S&P 500 (SPY, with dividends)", "RSP": "S&P 500 equal weight (RSP, with dividends)",
         "IDX_GSPC": "S&P 500 price index (^GSPC)"}


def adjusted_open(path):
    res = json.load(open(path))["chart"]["result"][0]
    gmt = res["meta"]["gmtoffset"]
    days = [int(np.datetime64(t + gmt, "s").astype("datetime64[D]").astype(str).replace("-", ""))
            for t in res["timestamp"]]
    q = res["indicators"]["quote"][0]
    f = lambda xs: np.array([np.nan if v is None else v for v in xs], float)
    close, opn = f(q["close"]), f(q["open"])
    adj = f(res["indicators"]["adjclose"][0]["adjclose"]) if "adjclose" in res["indicators"] else close
    return dict(zip(days, opn * adj / close))


def main(folder, npz, out, last="20240301"):
    dates = [int(d) for d in np.load(npz)["dates"]]
    cols = {}
    for key, name in NAMES.items():
        o = adjusted_open(os.path.join(folder, key + ".json"))
        cal = sorted(o)
        assert cal[-1] <= int(last), "a price after the allowed last day was downloaded"
        pos = {d: i for i, d in enumerate(cal)}
        r = []
        for d in dates:
            i = pos[d]
            a, b = o[cal[i + 1]], o[cal[i + 2]]
            assert np.isfinite(a) and np.isfinite(b)
            r.append(b / a - 1.0)
        cols[name] = r
        print(f"{name}: {len(r)} holding periods, first fill {cal[pos[dates[0]] + 1]}, last price {cal[pos[dates[-1]] + 2]}")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date"] + list(cols))
        for k, d in enumerate(dates):
            w.writerow([d] + [f"{cols[c][k]:.10f}" for c in cols])
    print(f"-> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
