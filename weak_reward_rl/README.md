# Weak-reward RL on a 200-stock portfolio environment (final project code)

Code, data, models and results of the report `../report/FinalReport.pdf`. Everything runs with the conda
environment `rl258`:

    cd weak_reward_rl
    ~/miniforge3/envs/rl258/bin/python <script>.py

## Names in the report

| Report | Script | Results folder (in `results_sp200*/`) |
|---|---|---|
| PPO, A2C, TD3, SAC, Multi-Head DQN | `train_baselines.py` | `baselines/` |
| Volatility-capped DQN | `train_vol_target_dqn.py` | `vol_target_dqn/` |
| Share-split PPO with PPO's default noise (stays in cash) | `train_orthogonal_macro_ppo.py` | `orthogonal_macro_ppo/log_std_0/` |
| Share-split PPO (no corrections) | `train_orthogonal_macro_ppo.py --log-std-init -2` | `orthogonal_macro_ppo/log_std_-2/` |
| Correction 1 only | `train_noise_reduced_ppo.py --variant factor_tilt` | `noise_reduced_ppo/factor_tilt/` |
| Corrections 2+3 only | `train_noise_reduced_ppo.py --variant gamma_paths` | `noise_reduced_ppo/gamma_paths/` |
| NoiseReduced-PPO (final model) | `train_noise_reduced_ppo.py --variant full` | `noise_reduced_ppo/full/` |
| NoiseReduced-PPO + β hedge | `train_noise_reduced_ppo.py --variant full_hedge` | `noise_reduced_ppo/full_hedge/` |
| Block bootstrap against equal weight | `eval_bootstrap.py` | `bootstrap/` |
| S&P 500 (SPY) and S&P 500 equal weight (RSP) | `eval_index_benchmark.py` | `bootstrap/index_returns.csv` |
| Controlled-signal experiment | `planted_signal.py`, `planted_gradient_diagnostics.py` | `results_sp200_planted/` |

The figures of the report are made by `../report/make_figures.py`.

## Environment and data

- **Universe.** 200 S&P 500 stocks with full history, chosen by mean dollar volume over 2008-03-19 .. 2008-08-08
  (before the first training decision), plus cash. `universe.py` reads the price file once at import.
- **Data.** `data/sp200_daily.npz` (adjusted OHLCV, 2008-03-19 .. 2026-12-04), `data/universe_sp200.csv` (the
  selection table), `data/sp200_dataset_next_open.npz` (features and price relatives, built by `data_features.py`),
  `data/calendar.npz` (the trading days used by `data_prices.py`).
- **Environment.** `custom_portfolio_env.py`: CustomPortfolioEnv (gymnasium), built on FinRL's
  PortfolioOptimizationEnv (`finrl_env/`, MIT licence, kept for the settlement cross-check in `check_environment.py`).
  - Long only, at most 3/N (1.5%) per stock, no limit on cash.
  - Decide after the close of day t, fill at the open of t+1, hold to the open of t+2.
  - FinRL's transaction remainder factor with a 5 bp fee.
  - Reward log(net return) − 0.0005 × turnover; training adds 0.0025.
- **State.** Nine features per stock (log returns over 1/5/10/20/50 days, 10- and 50-day volatility, RSI 14,
  MACD histogram z-scored over 50 days), from prices up to the decision close, plus the held weights.
- **Splits.** Cut at 70% and 85% of the calendar span: training 2008-08-11 .. 2021-06-02, validation
  2021-06-04 .. 2024-02-28 (688 days), test 2024-03-01 .. 2026-12-02 (692 days).
- **Execution rules.** Continuous methods move each stock by at most 1.35/N a day and cash by 0.05
  (`residual_actions.py`). The Multi-Head DQN moves ±0.5/N.

```
python -I data_prices.py <folder with TICKER.json> data/calendar.npz data/sp200_daily.npz data/universe_sp200.csv
python data_features.py        # data/sp200_dataset_next_open.npz and the no-look-ahead checks
python check_environment.py    # acceptance tests of the environment (incl. FinRL match)
```

## Modes (environment variables)

| Variable | "val" split that the scripts score | Results |
|---|---|---|
| none | validation period | `results_sp200/` |
| `WRR_INNER=1` | inner period 2018-09-05 .. 2021-06-02; models retrained on 2008-08 .. 2018-08 | `results_sp200_inner/` |
| `WRR_TEST=1` | test period 2024-03-01 .. 2026-12-02; training split unchanged | `results_sp200_test/` |

`base_common.time_split_dataset` implements the modes. The test mode was run once, on 2026-12-08, after every model
was frozen (below).

## Code

Scripts start with `data_`, `train_`, `eval_` or `planted_`; the other files are modules.

```
data_prices.py                  the price file from Yahoo chart files (python -I)
data_features.py                features, price relatives, splits, no-look-ahead checks
check_environment.py            acceptance tests of the environment and data
universe.py                     universe, price file, results folder of the mode
custom_portfolio_env.py         the environment;  finrl_env/  FinRL's original (cross-check only)
base_common.py                  time split and modes, VecNormalize settings, metrics, validation callback
residual_actions.py             daily step limit (1.35/N per stock, 0.05 for cash)

train_baselines.py              baselines: PPO, A2C, TD3, SAC, Multi-Head DQN           -> results*/baselines/
multihead_dqn.py                Multi-Head DQN (PyTorch)
train_vol_target_dqn.py         volatility-capped DQN (+ vol_target.py)                 -> results*/vol_target_dqn/
train_orthogonal_macro_ppo.py   share-split PPO (+ orthogonal_macro.py)                 -> results*/orthogonal_macro_ppo/log_std_<v>/
train_noise_reduced_ppo.py      NoiseReduced-PPO and its variants (+ factored_ppo.py)   -> results*/noise_reduced_ppo/<variant>/

eval_inner_period.py            inner-period table (WRR_INNER=1)
eval_bootstrap.py               paired circular block bootstrap of Sharpe ratios        -> results*/bootstrap/
eval_index_benchmark.py         SPY / RSP / ^GSPC returns with the accounts' timing (python -I, Yahoo chart files)

planted_signal.py               controlled-signal experiment (after the test; training and validation only)
planted_gradient_diagnostics.py gradient noise n95 of the controlled-signal experiment
```

Commands that produce the reported models and tables. Each trains what is missing and then scores; `--summary-only`
scores the saved checkpoints only.

```
python train_baselines.py
python train_vol_target_dqn.py
python train_orthogonal_macro_ppo.py                     # share-split PPO, default noise (log std 0)
python train_orthogonal_macro_ppo.py --log-std-init -2   # share-split PPO, noise 0.14 (the reported setting)
python train_noise_reduced_ppo.py --variant full         # also factor_tilt, gamma_paths, full_hedge
python eval_bootstrap.py --noise-reduced full gamma_paths full_hedge
WRR_INNER=1 python <the same scripts>;  WRR_INNER=1 python eval_inner_period.py
python planted_signal.py --model nr --ic 0.04 --seed 42  # nr, nrh, step1 x 4 levels x 3 seeds; then --summary-only
                                                         # (nr: NoiseReduced-PPO, nrh: + β hedge, step1: share-split PPO)
python planted_gradient_diagnostics.py [--trained]
```

A model's score is the mean over 3 seeds (42, 100, 2024) of the mean of its checkpoints at 90%, 95% and 100% of
training.

## Results

Every results folder has the same layout:

```
baselines/{ppo,a2c,td3,sac,mhdqn}/seed<k>/     baselines
vol_target_dqn/seed<k>/                        volatility-capped DQN
orthogonal_macro_ppo/log_std_0/seed<k>/        share-split PPO, default noise (log std 0)
orthogonal_macro_ppo/log_std_-2/seed<k>/       share-split PPO, noise 0.14 (the reported setting)
noise_reduced_ppo/factor_tilt/seed<k>/         correction 1 only
noise_reduced_ppo/gamma_paths/seed<k>/         corrections 2 + 3 only
noise_reduced_ppo/full/seed<k>/                NoiseReduced-PPO, corrections 1 + 2 + 3 (the final model)
noise_reduced_ppo/full_hedge/seed<k>/          NoiseReduced-PPO + β hedge, corrections 1 + 2 + 3 + 4
bootstrap/                                     returns.npz, levels.csv, sharpe_bootstrap.csv, index_returns.csv
```

A seed folder holds `ckpt_090/095/100` (`.zip`, or `.pt` for the DQNs), `vec_normalize_090/095/100.pkl`,
`config.json` and `val_log.csv`. Each model folder also holds `summary.csv`; the share-split PPO and the
volatility-capped DQN also have `cash_by_period.csv`.

- `results_sp200/`: the models of the report and their validation results.
- `results_sp200_inner/`: the inner-period models; `inner_period_summary.csv`.
- `results_sp200_test/`: the test-period results of the frozen models (summaries only; the test period was run
  once, after every model was frozen).
- `results_sp200_planted/`: the controlled-signal experiment, run after the test on training and validation data
  only (36 new runs, in `<model folder>/ic<IC>/seed<k>/`); `planted_summary.csv`, `planted_detection.csv`,
  `gradient_diagnostics*.csv`.

## Frozen models

The models were frozen on 2026-12-08, before the test run, and not changed afterwards. Some `config.json`
files and the test summary of `noise_reduced_ppo/` keep the variant names in use at training time: `factor` = `factor_tilt`, `train` = `gamma_paths`.
