# Results log

## Milestone 1 — working core (ingestion → models → 2022 holdout → simulation)

**Data:** 49,400 international matches, 1872-11-30 → 2026-06-09 (martj42), refreshed via
`python -m sportsbetting.cli ingest`. Home/Draw/Away split 49.0% / 22.7% / 28.3%.

**2022 World Cup holdout** — trained on every match before 2022-11-20, evaluated on the
64-match finals (`python -m sportsbetting.cli backtest --model all`):

| model | accuracy | RPS ↓ | log-loss ↓ | Brier ↓ |
|-------|---------:|------:|-----------:|--------:|
| naive base-rate | 0.438 | 0.2333 | 1.0674 | 0.6460 |
| Elo → logistic  | 0.484 | 0.2279 | 1.0824 | 0.6298 |
| **Dixon-Coles** | **0.531** | **0.2134** | **1.0400** | **0.6032** |
| ensemble (mean) | 0.516 | 0.2193 | 1.0566 | 0.6133 |

Dixon-Coles wins on all four metrics; RPS 0.213 is close to the bookmaker range (~0.19–0.20)
with no odds or player data yet. Raw Elo is slightly *worse than naive* on log-loss
(overconfident) — motivates the calibration step. Fitted home advantage exp(0.265)=1.30×
goals, rho −0.029 (both textbook).

**Monte-Carlo tournament simulation** (20,000 runs, pre-tournament model,
`python -m sportsbetting.cli simulate`):

| rank | team | P(champion) |
|---|---|---|
| 1 | Brazil | 40.2% |
| 2 | **Argentina (actual winner)** | **16.5%** |
| 3 | Portugal | 8.2% |
| 4 | Spain | 7.8% |
| 5 | England | 6.4% |

The model placed the eventual champion **2nd of 32**. Brazil's 40% is over-concentrated vs
the bookmaker ~20% — the goal model is overconfident in favourites, which calibration (P5)
should temper.

**Tests:** 9 passing, incl. an Elo no-leakage prefix-stability assertion and Dixon-Coles
probability/normalisation checks.

### Reproduce
```powershell
.\.venv\Scripts\python.exe -m sportsbetting.cli ingest
.\.venv\Scripts\python.exe -m sportsbetting.cli backtest --model all
.\.venv\Scripts\python.exe -m sportsbetting.cli simulate --sims 20000 --save
.\.venv\Scripts\python.exe -m pytest -q
```

### Honest caveats
- 64 matches is a noisy test; the robust verdict needs the multi-year walk-forward (P5).
- No betting ROI yet — that needs historical odds (P6), the primary-goal metric.
- Favourite overconfidence to be addressed by isotonic calibration (P5).

## Milestone 2 — feature layer + rich data (P2 + part of P4)

**Leakage-safe feature table** (`python -m sportsbetting.cli features`): 49,400 matches ×
36 columns. Features: Elo (pre-match ratings + diff), team form/rest/congestion
(`days_rest`, `matches_30d/60d`, `form_ppg_l10`, `gf_avg_l10`, `ga_avg_l10` as home/away +
diffs), and match-day weather. ~99.4% coverage (gaps = teams' first-ever matches). Two new
prefix-stability leakage tests pass (13 → 11 total incl. earlier; suite green).

**Weather** (`python -m sportsbetting.cli weather`): Open-Meteo, free + key-less, cached to
`data/raw` for offline re-runs. Pulled real match-day temp/humidity/precip/wind for all 64
Qatar 2022 matches (≈22–25 °C, no rain, ~60% humidity) + a `wx_heat_stress` proxy. Scales to
any match subset; full-history backfill is a longer rate-limited batch.

## Milestone 3 — squad strength (P4b) + gradient boosting & calibration (P5)

**Squad strength from FIFA ratings** (`python -m sportsbetting.cli squad`): FIFA editions
20-23 (Kaggle, via the user's API token) aggregated to per-nation strength (top-23/top-11
mean, best player, attack/midfield/defence/GK line strength, mean age). Each match is mapped
to the edition current at kickoff (Nov-2022 WC -> FIFA 23, released Sept 2022 = leakage-safe).
Covers 6,586 matches (2019-09 onward); earlier matches NaN. Feature table now 49,400 x 60.

**Gradient boosting + isotonic calibration + ensemble** (P5): XGBoost over the feature
table; isotonic-calibrated on a temporal slice; an Elo+DC+GBM calibrated ensemble.

WC2022 holdout (`backtest --model all`):

| model | acc | RPS ↓ | log-loss ↓ | Brier ↓ |
|-------|----:|------:|-----------:|--------:|
| naive | 0.438 | 0.2333 | 1.0674 | 0.6460 |
| elo | 0.484 | 0.2279 | 1.0824 | 0.6298 |
| **dixon_coles** | 0.531 | **0.2134** | **1.0400** | **0.6032** |
| gbm (calibrated) | 0.516 | 0.2248 | 1.0809 | 0.6232 |
| ensemble (calibrated) | 0.531 | 0.2176 | 1.0629 | 0.6063 |

**Honest verdict:** Dixon-Coles still wins on the 64-match holdout; the GBM/ensemble do **not**
beat it here. Two reasons, both real: (1) 64 matches is too noisy and distribution-shifted
(club-heavy training → all-neutral WC) for a flexible model to win; (2) GBM feature importances
are dominated by `elo_diff` (gain 23.5) and recent form, while **squad-strength features don't
crack the top 7** — they're NaN for ~77% of pre-2022 training matches, too sparse to help.

**To realise the squad-strength value:** add FIFA 15-19 editions (densify training coverage)
and/or judge on a recent-window **walk-forward** (2019-2022, where squad data is dense) rather
than the single noisy WC holdout. The multi-year walk-forward is the rigorous next step.

### Still open
- **Lineups** (StatsBomb, per-player on-pitch) — not yet ingested.
- **Odds for betting ROI (P6)** — confirmed: no clean World Cup odds dataset exists on Kaggle
  (only club-league odds). Plan: build the betting engine on club closing odds
  (football-data.co.uk), apply to internationals as odds are sourced.

## Milestone 4 — calibrated production / live model (P7)

`python -m sportsbetting.cli train` fits a **calibrated production model on ALL 49,400
matches** (now including the 2022 World Cup and everything through 2026-06-09). It is a
calibrated blend of Dixon-Coles (0.6) + Elo logistic (0.4); calibration (isotonic) is learned
from a recent **24-month out-of-sample** window (2024-06 → 2026-06, 2,108 matches) — a mini
walk-forward, leakage-safe. Persisted to `data/processed/production_model.joblib`.

Calibration measurably improved the recent out-of-sample window (lower = better):

| metric | before | after |
|--------|-------:|------:|
| log-loss | 0.8533 | **0.8328** |
| Brier | 0.4997 | **0.4900** |
| RPS | 0.1653 | **0.1621** |

`python -m sportsbetting.cli predict --home X --away Y [--neutral]` (or `--fixtures f.csv`)
forecasts any matchup → calibrated 1X2, expected goals, most-likely score, Elo. Probabilities
are now well-spread (e.g. Brazil-Argentina 29/31/40, no more 40%+ overconfidence on even
games). 2026 ratings look right (Spain 2225, Argentina 2187, France 2130, Brazil 2059).

**Daily / live workflow:**
```powershell
python -m sportsbetting.cli ingest --force      # refresh results (data runs to ~today)
python -m sportsbetting.cli train               # refit + recalibrate on everything
python -m sportsbetting.cli predict --fixtures tomorrow.csv   # forecast upcoming matches
```
`tomorrow.csv` columns: `home_team,away_team[,neutral]`. Open item: auto-pull the upcoming
fixture list (currently you supply the CSV).
