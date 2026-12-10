import os
import sys

assert os.environ.get("WRR_TEST", "0") != "1" and os.environ.get("WRR_INNER", "0") != "1", "standard mode only"
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "weak_reward_rl")
sys.path.insert(0, CODE)
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.path.join(HERE, "figures")
R = os.path.join(CODE, "results_sp200")
RI, RT, RP = R + "_inner", R + "_test", R + "_planted"

NR, S1, DQN, EW, SPY = ("NoiseReduced-PPO", "Step 1 (OrthogonalMacro-PPO)", "Multi-Head DQN", "Equal weight",
                        "S&P 500 (SPY)")
DISPLAY = {S1: "No corrections"}   # names used in the report
COLOR = {NR: "#257de0", S1: "#f47230", DQN: "#00b894", EW: "#191919", SPY: "#666666"}
STYLE = {EW: (0, (5, 2)), SPY: (0, (1, 1.5))}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "pdf.fonttype": 42, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def dates_of(d):
    return pd.to_datetime(np.asarray(d).astype(str), format="%Y%m%d")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("->", os.path.join(OUT, name))


# ---------------------------------------------------------------------------------------------- validation period
def validation_records():
    from base_common import FROZEN, TURNOVER_PENALTY, run_policy, time_split_dataset
    from custom_portfolio_env import CustomPortfolioEnv
    from train_baselines import EQUAL, score_setup
    import train_orthogonal_macro_ppo as step1
    import train_noise_reduced_ppo as nr
    seeds, check = [42, 100, 2024], []
    ds, _ = time_split_dataset()
    market = step1.market_features_for(ds)
    recs = {NR: nr.score("full", seeds, ds, market)[1],
            S1: step1.score_step1(seeds, ds, market, check, -2.0)[1],
            DQN: score_setup("mhdqn", seeds, ds, "static", check)[1]}
    env = CustomPortfolioEnv(block="ppo_base", split="val", dataset=ds, execution=FROZEN["execution"],
                             fee=FROZEN["fee"], turnover_penalty=TURNOVER_PENALTY,
                             max_stock_weight=FROZEN["max_stock_weight"])
    recs[EW] = [run_policy(env, lambda obs, e: EQUAL)]
    assert all(len(v) == 9 for k, v in recs.items() if k != EW)
    return recs


def fig_validation():
    cache = os.path.join(OUT, "validation_records.npz")   # values and cash of every account, so restyling needs no rerun
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        recs = z["recs"].item()
    else:
        recs = {k: [dict(dates=list(r["dates"]), values=list(r["values"]), cash=list(r["cash"])) for r in v]
                for k, v in validation_records().items()}
        os.makedirs(OUT, exist_ok=True)
        np.savez(cache, recs=np.array(recs, dtype=object))
    first = recs[EW][0]
    x = dates_of([first["dates"][0]] + list(first["dates"]))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
    for a in (ax, bx):
        a.axvspan(pd.Timestamp("2022-01-03"), pd.Timestamp("2022-10-12"), color="#f2f2f2", lw=0, zorder=0)
    for name in (EW, DQN, NR):
        v = np.mean([r["values"] for r in recs[name]], 0)
        ax.plot(x, v, color=COLOR[name], ls=STYLE.get(name, "-"), lw=1.2 if name == EW else 1.4, label=DISPLAY.get(name, name))
        if name != EW:
            c = pd.Series(np.mean([r["cash"] for r in recs[name]], 0)).rolling(20, min_periods=1).mean()
            bx.plot(x[1:], c, color=COLOR[name], lw=1.3, label=DISPLAY.get(name, name))
    ax.axhline(1.0, color=INK2, lw=0.6)
    ax.set_ylabel("Portfolio value (start = 1)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=2.2, columnspacing=1.0)
    ax.set_xlim(x[0], x[-1])
    ax.text(pd.Timestamp("2022-05-20"), ax.get_ylim()[0] + 0.01, "2022 bear market", ha="center", va="bottom",
            fontsize=6.5, color=INK2)
    bx.set_ylim(0, 1)
    bx.set_ylabel("Cash weight (20-day mean)")
    bx.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    bx.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    save(fig, "fig_validation.pdf")


# ---------------------------------------------------------------------------------------------- three periods
def sharpe_table():
    """Mean Sharpe ratio (rf = 0) of each model and of equal weight on the inner, validation and test periods."""
    def seeds_mean(t, col, value):
        rows = t[(t[col] == value) & t.seed.astype(str).str.fullmatch(r"\d+")]
        assert len(rows) == 3, (col, value, len(rows))
        return rows.sharpe_rf0.mean()

    out = {}
    for period, root in (("Inner", RI), ("Validation", R), ("Test", RT)):
        nrt = pd.read_csv(os.path.join(root, "noise_reduced_ppo", "summary.csv"))
        nrt["variant"] = nrt.variant.replace({"factor": "factor_tilt", "train": "gamma_paths"})
        if period == "Inner":
            t = pd.read_csv(os.path.join(root, "inner_period_summary.csv"))
            dqn = seeds_mean(t, "model", "Multi-Head DQN")
            s1 = seeds_mean(t, "model", "OrthogonalMacro-PPO, log std -2")
            ew = t.loc[t.model.str.startswith("Equal weight"), "sharpe_rf0"].iloc[0]
        else:
            b = pd.read_csv(os.path.join(root, "baselines", "summary.csv"))
            dqn = b.loc[(b.model == "Multi-Head DQN") & b.seed.str.startswith("mean"), "sharpe_rf0"].iloc[0]
            ew = b.loc[b.model.str.startswith("Equal weight"), "sharpe_rf0"].iloc[0]
            s = pd.read_csv(os.path.join(root, "orthogonal_macro_ppo", "log_std_-2", "summary.csv"))
            s1 = s.loc[s.model.str.startswith("OrthogonalMacro-PPO") & s.seed.str.startswith("mean"), "sharpe_rf0"].iloc[0]
        out[period] = {"Equal weight": ew, DQN: dqn, "No corrections": s1,
                       "Correction 1 only": seeds_mean(nrt, "variant", "factor_tilt"),
                       "Corrections 2+3 only": seeds_mean(nrt, "variant", "gamma_paths"),
                       "NoiseReduced-PPO": seeds_mean(nrt, "variant", "full"),
                       r"NR-PPO + $\beta$ hedge": seeds_mean(nrt, "variant", "full_hedge")}
    return pd.DataFrame(out)


def fig_periods():
    t = sharpe_table()
    print(t.round(3).to_string())
    d = (t - t.loc["Equal weight"]).drop("Equal weight")
    order = list(d.index)[::-1]
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    marks = {"Inner": ("o", "#9c9c9c", "Inner (2018–21)"), "Validation": ("s", "#666666", "Validation (2021–24)"),
             "Test": ("D", INK, "Test (2024–26)")}
    for i, p in enumerate(("Inner", "Validation", "Test")):
        m, c, lab = marks[p]
        y = np.arange(len(order)) + (i - 1) * 0.22
        ax.scatter(d.loc[order, p], y, marker=m, s=18, color=c, edgecolor="white", linewidth=0.5, label=lab, zorder=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Sharpe ratio minus equal weight's (right: better)")
    ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.2)
    save(fig, "fig_periods.pdf")


# ---------------------------------------------------------------------------------------------- test period
def fig_test():
    z = np.load(os.path.join(RT, "bootstrap", "returns.npz"))
    keys = {NR: "NoiseReduced-PPO_(1_+_2_+_3)", S1: "OrthogonalMacro-PPO_(noise_0.14)", DQN: "Multi-Head_DQN",
            EW: "Equal_weight", SPY: "S&P_500_(SPY,_with_dividends)"}
    d = list(z["dates"])
    x = dates_of([d[0]] + d)
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for name in (SPY, EW, DQN, NR):
        r = z[keys[name]]
        v = np.mean(np.concatenate([np.ones((len(r), 1)), np.cumprod(1 + r, 1)], 1), 0)
        ax.plot(x, v, color=COLOR[name], ls=STYLE.get(name, "-"), lw=1.2 if name in (EW, SPY) else 1.4, label=DISPLAY.get(name, name))
    ax.axhline(1.0, color=INK2, lw=0.6)
    ax.set_ylabel("Portfolio value (start = 1)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=2.2, columnspacing=1.0)
    ax.set_xlim(x[0], x[-1])
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    save(fig, "fig_test.pdf")


# ---------------------------------------------------------------------------------------------- planted signal
def fig_planted():
    t = pd.read_csv(os.path.join(RP, "planted_summary.csv"))
    det = pd.read_csv(os.path.join(RP, "planted_detection.csv"))
    print(det.to_string())
    levels = [0.01, 0.02, 0.04, 0.08]
    tstat = {round(r.ic, 3): r for r in det.itertuples()}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.3))
    series = (("NoiseReduced-PPO (1 + 2 + 3)", NR, COLOR[NR], "-", "o"),
              ("NoiseReduced-PPO + beta hedge (1 + 2 + 3 + 4)", r"NoiseReduced-PPO + $\beta$ hedge", COLOR[NR],
               (0, (4, 1.5)), "s"),
              ("OrthogonalMacro-PPO, noise 0.14 (Step 1)", "No corrections", COLOR[S1], "-", "^"))
    xs = np.log2(levels)
    rule = t[t.model.str.startswith("Oracle")].set_index("ic").exposure.reindex(levels)
    ax.plot(xs, rule.values, color=INK, ls=(0, (1, 1.5)), lw=1.2, label="Known-signal rule")
    for key, label, c, ls, m in series:
        g = t[t.model == key].groupby("ic").exposure
        mean, lo, hi = g.mean().reindex(levels), g.min().reindex(levels), g.max().reindex(levels)
        ax.fill_between(xs, lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(xs, mean, color=c, ls=ls, marker=m, ms=4, mec="white", mew=0.5, label=label)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylabel(r"Exposure $\sum_i\, p_i\, g_i$")
    ax.set_title("(a) Signal learned (mean; band: seed range)", loc="left")
    ax.set_ylim(-0.03, 0.75)
    ax.legend(loc="upper left")

    g0 = pd.read_csv(os.path.join(RP, "gradient_diagnostics.csv"))
    g1 = pd.read_csv(os.path.join(RP, "gradient_diagnostics_trained.csv"))
    for frame, reward, label, c, ls, m in ((g0, "raw", "Start of training, raw reward", INK2, "-", "o"),
                                           (g0, "hedged", r"Start of training, $\beta$-hedged reward", COLOR[NR],
                                            (0, (4, 1.5)), "s"),
                                           (g1, "raw", "End of training (NoiseReduced-PPO)", COLOR[NR], "-", "^")):
        s = frame[(frame.reward == reward) & frame.ic.isin(levels)].set_index("ic").batches_for_95pct.reindex(levels)
        s = s.where(np.isfinite(s))
        bx.plot(xs, s.values, color=c, ls=ls, marker=m, ms=4, mec="white", mew=0.5, label=label)
    bx.axhline(992, color=INK, lw=0.8, ls=(0, (5, 2)))
    bx.text(xs[0], 992 * 1.15, "one training run: 992 updates", fontsize=6.5, color=INK2, va="bottom")
    bx.set_yscale("log")
    bx.set_ylim(2, 4e5)
    bx.set_ylabel("Batches needed (95% confidence)")
    bx.set_title("(b) Gradient noise toward the signal", loc="left")
    bx.legend(loc="upper right", fontsize=6.5)
    for a in (ax, bx):
        a.set_xticks(xs)
        a.set_xticklabels([f"{ic:g}\n(t = {tstat[ic].t_train:.1f})" if hasattr(tstat[ic], "t_train") else f"{ic:g}"
                           for ic in levels])
        a.set_xlabel("Planted IC (t of the realised IC on the training period)")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_planted.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["validation", "periods", "test", "planted"]
    for w in which:
        globals()["fig_" + w]()
