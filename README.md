# SportsBetting — International Football Prediction & Betting Model

A from-scratch pipeline that predicts international football match outcomes (World Cup
centred), produces **well-calibrated probabilities**, benchmarks them against bookmaker
odds, and backtests a value-betting / staking strategy for ROI.

The headline experiment: **train on all international football history before the 2022
Qatar World Cup, then hold out the 2022 World Cup** — predict every match and Monte-Carlo
simulate the bracket to see who the model thinks wins vs. who actually won (Argentina).
Then extend the data through 2023–2026 to run on upcoming fixtures.

> **Honest expectations.** Beating a sharp bookmaker on a major tournament is hard. The
> realistic target is good calibration and small positive closing-line value (CLV), not
> guaranteed profit. Results — including losses — are reported truthfully.

## Quick start

```powershell
# 1. Create + activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install the package + dependencies
pip install -e .

# 3. Pull the base data (international results, 1872–present)
python -m sportsbetting.cli ingest

# 4. (later) run the headline backtest
python -m sportsbetting.cli backtest --holdout wc2022
```

## How it works (layered model)

1. **Elo ratings** — chronologically maintained, international-tuned (margin of victory,
   home/neutral adjustment). A strong, simple baseline + a feature.
2. **Dixon-Coles / Poisson goal model** — time-decayed attack/defence strengths → full
   scoreline distribution → every market (1X2, over/under, BTTS, correct score, handicap).
3. **Gradient boosting** — on engineered, leakage-safe features (Elo & rank diffs, form,
   rest/travel, lineup-based squad strength, weather, tournament importance, …).
4. **Ensemble + isotonic calibration** — blended probabilities, calibrated on a temporal
   validation window. Calibration is judged as seriously as accuracy.

## Evaluation

- **Walk-forward** (expanding window) across all history — the robust verdict.
- **2022 WC holdout** + **Monte-Carlo tournament simulation** — the showcase.
- Metrics: **RPS** (primary), log-loss, Brier, accuracy, calibration curves.
- **Betting backtest**: devig odds → model edge → flat & fractional-Kelly staking → ROI,
  yield, drawdown, hit rate, CLV.

## Layout

```
src/sportsbetting/
  ingest/    download + parse each data source
  features/  leakage-safe feature builders (walk-forward)
  models/    elo, dixon_coles, poisson, gbm, ensemble, calibration
  backtest/  walk_forward, metrics, simulate_tournament
  betting/   odds devig, value detection, staking, roi
  cli.py     command-line entrypoint
configs/     yaml experiment configs
data/        raw / interim / processed parquet cache (gitignored)
reports/     figures + backtest tables
tests/       unit tests incl. no-leakage assertions
```

See `C:\Users\olekj\.claude\plans\hey-claude-i-want-fuzzy-babbage.md` for the full plan.
