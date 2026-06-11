"""Command-line entrypoint:  python -m sportsbetting.cli <command> [options].

Commands grow per build phase. Currently implemented:
  ingest   download + build the processed match table (P1)
"""
from __future__ import annotations

import argparse
import logging
import sys


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest.results import build_matches

    df = build_matches(force=args.force)
    n_neutral = int(df["neutral"].sum())
    print(f"\nMatches:        {len(df):,}")
    print(f"Date range:     {df['date'].min().date()} .. {df['date'].max().date()}")
    print(f"Neutral venues: {n_neutral:,} ({n_neutral / len(df):.1%})")
    print(f"Tournaments:    {df['tournament'].nunique():,} distinct")
    print("\nResult split (home perspective):")
    print(df["result"].value_counts(normalize=True).round(3).to_string())
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    from . import config as cfg_mod
    from .backtest.holdout import run_all_models, run_wc2022_backtest

    cfg = cfg_mod.load_config()

    if args.model == "all":
        table = run_all_models(cfg)
        print("\n=== 2022 World Cup holdout - model comparison ===")
        print(f"{'model':<13}{'acc':>7}{'RPS':>9}{'logloss':>10}{'Brier':>9}   (lower RPS/logloss/Brier better)")
        for name, m in table.items():
            print(f"{name:<13}{m['accuracy']:>7.3f}{m['rps']:>9.4f}{m['log_loss']:>10.4f}{m['brier']:>9.4f}")
        return 0

    pred, results = run_wc2022_backtest(cfg, model=args.model)
    print(f"\n=== 2022 World Cup holdout ({args.model}) ===")
    print(f"matches:   {results['n']}")
    print(f"accuracy:  {results['accuracy']:.3f}")
    print(f"RPS:       {results['rps']:.4f}   [lower better]")
    print(f"log-loss:  {results['log_loss']:.4f}")
    print(f"Brier:     {results['brier']:.4f}")

    if args.show:
        cols = ["date", "home_team", "away_team", "home_score", "away_score",
                "p_home", "p_draw", "p_away", "pred", "result", "correct"]
        with pd.option_context("display.max_rows", None, "display.width", 200):
            print("\n" + pred[cols].round(3).to_string(index=False))

    if args.save:
        from .config import REPORTS_DIR, ensure_dirs
        ensure_dirs()
        out = REPORTS_DIR / "wc2022_backtest.csv"
        pred.to_csv(out, index=False)
        print(f"\nsaved per-match predictions -> {out}")
    return 0


def _cmd_weather(args: argparse.Namespace) -> int:
    import pandas as pd

    from . import config as cfg_mod
    from .backtest.holdout import select_wc2022
    from .config import PROCESSED_DIR, ensure_dirs
    from .ingest.results import load_matches
    from .ingest.weather import build_match_weather

    cfg = cfg_mod.load_config()
    matches = load_matches()
    if args.scope == "wc2022":
        subset = select_wc2022(matches, cfg)
    else:  # year-from
        subset = matches[matches["year"] >= args.year_from]
        print(f"WARNING: geocoding/fetching weather for {len(subset):,} matches "
              f"(>= {args.year_from}); this can take a while and hits a rate-limited free API.")

    wx = build_match_weather(subset)
    out = PROCESSED_DIR / "weather.parquet"
    if out.exists() and not wx.empty:
        prev = pd.read_parquet(out)
        wx = pd.concat([prev, wx]).drop_duplicates("match_id", keep="last")
    ensure_dirs()
    wx.to_parquet(out, index=False)
    print(f"weather cached for {len(wx):,} matches -> {out}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from . import config as cfg_mod
    from .ingest.results import load_matches
    from .models.production import MODEL_PATH, ProductionModel

    cfg = cfg_mod.load_config()
    matches = load_matches()
    pm = ProductionModel(calib_months=args.calib_months, blend_dc=args.blend_dc).fit(matches, cfg)
    pm.save()

    r = pm.calib_report
    print(f"\nTrained through {pm.trained_through.date()} on {len(matches):,} matches "
          f"(includes the 2022 World Cup and everything since).")
    print(f"Calibration window: last {pm.calib_months} months from {r['window_from']} "
          f"({r['n_calib']} out-of-sample matches).")
    print("\nCalibration effect on that out-of-sample window (lower = better):")
    print(f"  {'metric':<10}{'before':>10}{'after':>10}")
    for k in ("log_loss", "brier", "rps"):
        print(f"  {k:<10}{r['uncalibrated'][k]:>10}{r['calibrated'][k]:>10}")
    print(f"\nsaved -> {MODEL_PATH}")
    return 0


def _outcome_pick(row: dict) -> str:
    label = {"p_home": row["home"], "p_draw": "Draw", "p_away": row["away"]}
    key = max(("p_home", "p_draw", "p_away"), key=lambda k: row[k])
    return f"{label[key]} ({row[key]:.0%})"


def _print_forecasts(rows: list[dict]) -> None:
    for r in rows:
        venue = "neutral" if r["neutral"] else f"{r['home']} home"
        if r["unseen_teams"]:
            print(f"  ! unseen team(s) {r['unseen_teams']} -> using average rating")
        print(f"\n  {r['home']} vs {r['away']}  ({venue})")
        print(f"    1X2:  home {r['p_home']:.0%}  |  draw {r['p_draw']:.0%}  |  away {r['p_away']:.0%}")
        print(f"    expected goals {r['exp_goals_home']} - {r['exp_goals_away']}  "
              f"(most likely score {r['likely_score']})  |  Elo {r['elo_home']} vs {r['elo_away']}")
        print(f"    -> pick: {_outcome_pick(r)}")


def _cmd_predict(args: argparse.Namespace) -> int:
    import pandas as pd

    from .models.production import MODEL_PATH, ProductionModel

    if not MODEL_PATH.exists():
        print("No trained model found. Run first:  python -m sportsbetting.cli train")
        return 1
    pm = ProductionModel.load()

    if args.fixtures:
        fx = pd.read_csv(args.fixtures)
        if "neutral" not in fx.columns:
            fx["neutral"] = False
        rows = [pm.predict_match(r.home_team, r.away_team, bool(r.neutral))
                for r in fx.itertuples(index=False)]
    elif args.home and args.away:
        rows = [pm.predict_match(args.home, args.away, args.neutral)]
    else:
        demos = [("Brazil", "Argentina"), ("France", "England"), ("Spain", "Germany")]
        print("(no fixture given - showing example neutral-venue matchups)")
        rows = [pm.predict_match(h, a, True) for h, a in demos]

    print(f"\nForecasts (model trained through {pm.trained_through.date()}):")
    _print_forecasts(rows)
    return 0


def _cmd_squad(args: argparse.Namespace) -> int:
    from .config import PROCESSED_DIR, ensure_dirs
    from .ingest.results import load_matches
    from .ingest.squad_strength import build_match_squad

    sq = build_match_squad(load_matches())
    ensure_dirs()
    out = PROCESSED_DIR / "squad_strength.parquet"
    sq.to_parquet(out, index=False)
    print(f"squad strength cached for {len(sq):,} matches -> {out}")
    if not sq.empty:
        print("\ncolumns:", [c for c in sq.columns if c != "match_id"][:8], "...")
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    from .features.build import build_feature_table

    feats = build_feature_table(save=True)
    feat_cols = [c for c in feats.columns if c.endswith("_diff") or c.startswith(("home_", "away_"))]
    print(f"\nfeature table: {len(feats):,} matches x {feats.shape[1]} columns")
    print(f"feature columns: {len(feat_cols)}")
    cov = feats[feat_cols].notna().mean().sort_values()
    print("\nlowest-coverage features (fraction non-null):")
    print(cov.head(6).round(3).to_string())
    print("\nsample (2022 World Cup final):")
    final = feats[(feats.home_team.isin(["Argentina", "France"]))
                  & (feats.away_team.isin(["Argentina", "France"]))
                  & (feats.year == 2022)]
    show = ["date", "home_team", "away_team", "elo_diff",
            "form_ppg_l10_diff", "days_rest_diff", "matches_30d_diff"]
    if not final.empty:
        disp = final[show].copy()
        num = disp.select_dtypes("number").columns
        disp[num] = disp[num].round(2)
        print(disp.to_string(index=False))
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    import pandas as pd

    from . import config as cfg_mod
    from .backtest.holdout import _prepare
    from .backtest.simulate_tournament import simulate, verify_team_names
    from .models.poisson import DixonColesModel

    cfg = cfg_mod.load_config()
    train, _test, start = _prepare(cfg)
    dc = DixonColesModel.from_config(cfg).fit(train, ref_date=start)

    missing = verify_team_names(dc)
    if missing:
        print(f"WARNING: teams unseen in training (using average rates): {missing}")

    print(f"\nsimulating the 2022 World Cup {args.sims:,} times (model trained on pre-tournament data only)...")
    result = simulate(dc, n_sims=args.sims)
    with pd.option_context("display.width", 200, "display.max_rows", 32):
        print("\n=== Monte-Carlo 2022 World Cup - model's pre-tournament forecast ===")
        print(result.table.round(3).to_string(index=False))

    champ = result.table.iloc[0]
    print(f"\nModel favourite: {champ['team']} (P(champion)={champ['P(champion)']:.1%})")
    print("Actual winner:   Argentina")
    arg = result.table[result.table["team"] == "Argentina"]
    if not arg.empty:
        print(f"Model gave Argentina P(champion)={float(arg['P(champion)'].iloc[0]):.1%} "
              f"(rank {int(arg.index[0]) + 1} of 32)")

    if args.save:
        from .config import REPORTS_DIR, ensure_dirs
        ensure_dirs()
        out = REPORTS_DIR / "wc2022_simulation.csv"
        result.table.to_csv(out, index=False)
        print(f"\nsaved simulation table -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sportsbetting", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="download + build the processed match table")
    p_ingest.add_argument("--force", action="store_true", help="bypass the download cache")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_bt = sub.add_parser("backtest", help="run the 2022 World Cup holdout backtest")
    p_bt.add_argument("--holdout", default="wc2022", choices=["wc2022"],
                      help="which holdout experiment to run")
    p_bt.add_argument("--model", default="all",
                      choices=["elo", "dixon_coles", "gbm", "ensemble", "all"],
                      help="model to evaluate (default: all = comparison table)")
    p_bt.add_argument("--show", action="store_true", help="print the per-match prediction table")
    p_bt.add_argument("--save", action="store_true", help="write predictions to reports/")
    p_bt.set_defaults(func=_cmd_backtest)

    p_wx = sub.add_parser("weather", help="fetch + cache match-day weather (Open-Meteo)")
    p_wx.add_argument("--scope", default="wc2022", choices=["wc2022", "year-from"],
                      help="which matches to fetch weather for")
    p_wx.add_argument("--year-from", type=int, default=2018,
                      help="with --scope year-from: earliest year to fetch")
    p_wx.set_defaults(func=_cmd_weather)

    p_train = sub.add_parser("train", help="train + calibrate the production model on ALL data")
    p_train.add_argument("--calib-months", type=int, default=24,
                         help="recent out-of-sample window (months) used to learn calibration")
    p_train.add_argument("--blend-dc", type=float, default=0.6,
                         help="weight on Dixon-Coles in the blend (Elo gets the remainder)")
    p_train.set_defaults(func=_cmd_train)

    p_pred = sub.add_parser("predict", help="forecast upcoming matchups with the trained model")
    p_pred.add_argument("--home", help="home team")
    p_pred.add_argument("--away", help="away team")
    p_pred.add_argument("--neutral", action="store_true", help="neutral venue (tournament)")
    p_pred.add_argument("--fixtures", help="CSV with home_team,away_team[,neutral] for batch forecasts")
    p_pred.set_defaults(func=_cmd_predict)

    p_sq = sub.add_parser("squad", help="build + cache FIFA squad-strength features")
    p_sq.set_defaults(func=_cmd_squad)

    p_feat = sub.add_parser("features", help="build + summarise the per-match feature table")
    p_feat.set_defaults(func=_cmd_features)

    p_sim = sub.add_parser("simulate", help="Monte-Carlo simulate the 2022 World Cup bracket")
    p_sim.add_argument("--sims", type=int, default=20000, help="number of simulations")
    p_sim.add_argument("--save", action="store_true", help="write the simulation table to reports/")
    p_sim.set_defaults(func=_cmd_simulate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(getattr(args, "verbose", False))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
