import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
UNIVERSES = {"sp200": dict(prices="sp200_daily.npz", prefix="sp200", results="results_sp200")}
UNIVERSE = os.environ.get("WRR_UNIVERSE", "sp200")
if UNIVERSE not in UNIVERSES:
    raise ValueError(f"WRR_UNIVERSE must be one of {sorted(UNIVERSES)}, not {UNIVERSE!r}")
SPEC = UNIVERSES[UNIVERSE]
PRICES = os.path.join(HERE, "data", SPEC["prices"])
DATA_PREFIX = SPEC["prefix"]
# WRR_INNER=1: the inner split of the training period (base_common.time_split_dataset): models train on its first part
# and are scored on its last 2.7 years; the real validation and test periods are not used. Results in <results>_inner/.
INNER = os.environ.get("WRR_INNER", "0") == "1"
# WRR_TEST=1: the one run on the locked test period, after every model was frozen. The "val" split of every scoring
# script becomes the test period; the models are read from <results>_test/, a checksum-verified copy of <results>/.
TEST = os.environ.get("WRR_TEST", "0") == "1"
if INNER and TEST:
    raise ValueError("WRR_INNER and WRR_TEST cannot both be set")
RESULTS_ROOT = os.path.join(HERE, SPEC["results"] + ("_inner" if INNER else "_test" if TEST else ""))
with np.load(PRICES) as _d:
    N_STOCKS = int(_d["tickers"].shape[0])
