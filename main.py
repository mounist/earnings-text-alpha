"""EarningsTextAlpha — end-to-end pipeline driver.

Stages:
    data      pull WRDS → parquet cache
    signals   SUE + FinBERT scoring + PCA of embeddings
    validate  rank-IC, bootstrap CI, FF4 regression, GBM
    portfolio CVXPY MV + Q5-Q1 walk-forward backtest

Run everything:
    python main.py
Individual stage:
    python main.py --stage validate
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS_DIR, SEED, TEST_START, TRAIN_END, START_DATE, END_DATE


def _seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    print(f"[main] wrote {path}")


def stage_data(refresh: bool) -> dict:
    from data.wrds_loader import load_all
    frames = load_all(refresh=refresh)
    # Attach cusip8 to transcripts via companyid → gvkey → cusip bridge
    cmap = frames["transcript_cusip_map"][["companyid", "cusip8"]]
    frames["transcripts"] = frames["transcripts"].merge(cmap, on="companyid", how="left")
    print(
        f"[main] transcripts rows={len(frames['transcripts']):,}  "
        f"with cusip8={frames['transcripts']['cusip8'].notna().sum():,}"
    )
    return frames


def stage_signals(frames: dict) -> dict:
    # Resume from cached signals if present (check before heavy imports)
    sue_p = RESULTS_DIR / "sue_signal.parquet"
    sent_p = RESULTS_DIR / "finbert_sentiment.parquet"
    emb_p = RESULTS_DIR / "finbert_cls_embeddings.npy"
    if sue_p.exists() and sent_p.exists() and emb_p.exists():
        import pandas as _pd
        print("[signals] loading cached SUE + sentiment + embeddings")
        sue = _pd.read_parquet(sue_p)
        sent = _pd.read_parquet(sent_p)
        E = np.load(emb_p)
        pca = {"explained_variance_ratio": np.load(RESULTS_DIR / "pca_evr.npy")}
        return {"sue": sue, "sent": sent, "E": E, "pca": pca}

    from signals.sue_signal import compute_sue
    from signals.finbert_signal import FinBertScorer, score_transcripts
    from signals.embeddings import (
        FinBertEmbedder,
        cosine_similarity_matrix,
        event_concatenated_text,
        pca_analysis,
    )

    t0 = time.perf_counter()
    sue = compute_sue(frames["ibes_actuals"], frames["ibes_estimates"])
    print(f"[signals] SUE rows={len(sue):,}  t={time.perf_counter()-t0:.1f}s")

    t0 = time.perf_counter()
    # Only score events whose companyid has a CUSIP mapping (downstream join needs it)
    tx = frames["transcripts"]
    tx_cusip = tx[tx["cusip8"].notna()].copy()
    sent = score_transcripts(tx_cusip, scorer=FinBertScorer())
    # Attach cusip8 via companyid
    cmap = frames["transcript_cusip_map"][["companyid", "cusip8"]]
    sent = sent.merge(cmap, on="companyid", how="left")
    print(
        f"[signals] FinBERT events={len(sent):,}  with cusip8={sent['cusip8'].notna().sum():,}  "
        f"t={time.perf_counter()-t0:.1f}s"
    )

    # Linear-algebra: embeddings + PCA + cosine similarity (smaller sample for CPU)
    _cat = event_concatenated_text(frames["transcripts"])
    ev_text = _cat.sample(n=min(500, len(_cat)), random_state=SEED).reset_index(drop=True)
    E = FinBertEmbedder().embed(ev_text["text"].tolist())
    pca = pca_analysis(E, n_components=50)
    cos = cosine_similarity_matrix(E[:200])  # NxN demo
    print(
        f"[signals] PCA: top-5 EVR={pca['explained_variance_ratio'][:5].round(3)}  "
        f"cum@20={pca['cumulative_evr'][19]:.3f}"
    )

    sue.to_parquet(RESULTS_DIR / "sue_signal.parquet", index=False)
    sent.to_parquet(RESULTS_DIR / "finbert_sentiment.parquet", index=False)
    np.save(RESULTS_DIR / "finbert_cls_embeddings.npy", E)
    np.save(RESULTS_DIR / "pca_evr.npy", pca["explained_variance_ratio"])
    np.save(RESULTS_DIR / "cosine_sim_200.npy", cos)

    return {"sue": sue, "sent": sent, "E": E, "pca": pca}


def stage_validate(frames: dict, sigs: dict) -> dict:
    from portfolio.backtest import combined_signal
    from validation.ic_analysis import (
        attach_forward_returns,
        forward_returns,
        ic_summary,
        rank_ic_timeseries,
    )
    from validation.stochastic import run_by_quintile

    combo = combined_signal(sigs["sue"], sigs["sent"])
    print(f"[validate] combined events={len(combo):,}")

    t0 = time.perf_counter()
    fwd = forward_returns(frames["crsp_daily"])
    print(f"[validate] fwd-returns rows={len(fwd):,}  t={time.perf_counter()-t0:.1f}s")

    ev_fwd = attach_forward_returns(combo, fwd)
    ic_ts = rank_ic_timeseries(ev_fwd, signal_col="score")
    ic_tbl = ic_summary(ic_ts)
    ic_tbl_is = ic_summary(ic_ts, date_from=START_DATE, date_to=TRAIN_END)
    ic_tbl_oos = ic_summary(ic_ts, date_from=TEST_START, date_to=END_DATE)
    print("[validate] rank-IC (full sample):\n", ic_tbl.round(4))
    print(f"[validate] rank-IC (IS {START_DATE}..{TRAIN_END}):\n", ic_tbl_is.round(4))
    print(f"[validate] rank-IC (OOS {TEST_START}..{END_DATE}):\n", ic_tbl_oos.round(4))
    ic_tbl.to_csv(RESULTS_DIR / "rank_ic_summary.csv")
    ic_tbl_is.to_csv(RESULTS_DIR / "rank_ic_summary_is.csv")
    ic_tbl_oos.to_csv(RESULTS_DIR / "rank_ic_summary_oos.csv")

    gbm_tbl = run_by_quintile(combo, signal_col="score", crsp=frames["crsp_daily"])
    print("[validate] GBM by quintile:\n", gbm_tbl.round(4))
    gbm_tbl.to_csv(RESULTS_DIR / "gbm_by_quintile.csv")

    return {"combo": combo, "ic_tbl": ic_tbl, "gbm_tbl": gbm_tbl}


def stage_portfolio(frames: dict, val: dict, sigs: dict) -> dict:
    from portfolio.backtest import (
        combined_signal_weighted,
        performance_stats,
        quintile_portfolio_returns,
        split_train_test,
        vw_market_return,
    )
    from validation.factor_regression import ff4_regression
    from validation.ic_analysis import compute_signal_ic

    # --- IC-weighted signal combination ---
    # Each signal's weight is proportional to its demonstrated predictive
    # power (rank-IC) on the training period.
    combo = val["combo"]
    combo_train = combo[combo["event_date"] <= pd.Timestamp(TRAIN_END)]

    ic_sue = compute_signal_ic(
        combo_train.rename(columns={"sue_z": "_sue_eval"}),
        frames["crsp_daily"],
        signal_col="_sue_eval",
    )
    ic_sent = compute_signal_ic(
        combo_train.rename(columns={"sent_z": "_sent_eval"}),
        frames["crsp_daily"],
        signal_col="_sent_eval",
    )

    total_ic = ic_sue + ic_sent
    if total_ic <= 0:
        w_sue, w_sent = 0.5, 0.5
        print("[portfolio] IC weights fallback to equal (both ICs <= 0)")
    else:
        w_sue = ic_sue / total_ic
        w_sent = ic_sent / total_ic

    print(f"[portfolio] IS rank-IC: sue={ic_sue:.4f}  sent={ic_sent:.4f}")
    print(f"[portfolio] IC-weighted signal weights: w_sue={w_sue:.3f}  w_sent={w_sent:.3f}")

    import json as _json
    ic_weights_out = {
        "method": "IC-weighted",
        "ic_sue_train": ic_sue,
        "ic_sent_train": ic_sent,
        "w_sue": w_sue,
        "w_sent": w_sent,
    }
    (RESULTS_DIR / "signal_weights.json").write_text(
        _json.dumps(ic_weights_out, indent=2)
    )

    combo_opt = combined_signal_weighted(sigs["sue"], sigs["sent"], w_sue, w_sent)
    qr = quintile_portfolio_returns(combo_opt, frames["crsp_daily"], signal_col="score")
    if qr.empty:
        print("[portfolio] no positions generated")
        return {}
    train_r, test_r = split_train_test(qr["ret"])
    train_n, test_n = split_train_test(qr["ret_net"])
    print(f"[portfolio] train days={len(train_r)}  test days={len(test_r)}")
    print(f"[portfolio] avg n_positions: {qr['n_positions'].mean():.1f}  "
          f"avg tc_drag/day: {qr['tc_drag'].mean()*1e4:.2f}bps")

    stats = {
        "ic_weights": {"w_sue": w_sue, "w_sent": w_sent},
        "gross": {
            "full": performance_stats(qr["ret"]),
            "train": performance_stats(train_r),
            "test_oos": performance_stats(test_r),
        },
        "net_of_costs": {
            "full": performance_stats(qr["ret_net"]),
            "train": performance_stats(train_n),
            "test_oos": performance_stats(test_n),
        },
    }
    print(f"[portfolio] OOS gross: {json.dumps(stats['gross']['test_oos'], indent=2)}")
    print(f"[portfolio] OOS net  : {json.dumps(stats['net_of_costs']['test_oos'], indent=2)}")
    _save_json(stats, RESULTS_DIR / "portfolio_stats.json")
    qr.to_parquet(RESULTS_DIR / "portfolio_daily.parquet")

    # FF4 regression on OOS (gross and net)
    ff = ff4_regression(test_r, frames["ff_factors"])
    _save_json({k: v for k, v in ff.items() if k != "summary_text"}, RESULTS_DIR / "ff4_oos.json")
    (RESULTS_DIR / "ff4_oos_summary.txt").write_text(ff["summary_text"])
    ff_net = ff4_regression(test_n, frames["ff_factors"])
    _save_json({k: v for k, v in ff_net.items() if k != "summary_text"}, RESULTS_DIR / "ff4_oos_net.json")
    (RESULTS_DIR / "ff4_oos_net_summary.txt").write_text(ff_net["summary_text"])

    # Benchmark
    mkt = vw_market_return(frames["crsp_daily"])
    mkt_oos = mkt.loc[TEST_START:]
    bench_stats = performance_stats(mkt_oos)
    print(f"[portfolio] benchmark OOS: {bench_stats}")
    _save_json(bench_stats, RESULTS_DIR / "benchmark_oos.json")

    # ── Monthly rebalance backtest (clean framework) ─────────────────
    from portfolio.backtest import monthly_rebalance_backtest

    print("\n[portfolio] Running monthly rebalance backtest ...")
    monthly_bt = monthly_rebalance_backtest(
        sigs["sue"],
        sigs["sent"],
        frames["crsp_daily"],
    )

    if not monthly_bt.empty:
        # IS / OOS split
        train_gross, test_gross = split_train_test(monthly_bt["ret_gross"])
        train_net,   test_net   = split_train_test(monthly_bt["ret_net"])

        stats_monthly = {
            "is_gross":  performance_stats(train_gross),
            "is_net":    performance_stats(train_net),
            "oos_gross": performance_stats(test_gross),
            "oos_net":   performance_stats(test_net),
        }

        print("\n[portfolio] Monthly Rebalance — OOS Performance:")
        for key in ["oos_gross", "oos_net"]:
            s = stats_monthly[key]
            print(
                f"  {key}: ret={s.get('ann_return',0)*100:+.1f}%  "
                f"vol={s.get('ann_vol',0)*100:.1f}%  "
                f"SR={s.get('sharpe',0):.2f}  "
                f"DD={s.get('max_drawdown',0)*100:.1f}%"
            )

        # Average positions
        import config as _cfg_main
        oos_bt = monthly_bt[monthly_bt.index >= pd.Timestamp(_cfg_main.TEST_START)]
        print(f"  avg n_long:  {oos_bt['n_long'].mean():.1f}")
        print(f"  avg n_short: {oos_bt['n_short'].mean():.1f}")

        # FF4 regression on OOS net returns
        if "ff_factors" in frames:
            ff_monthly = ff4_regression(test_net, frames["ff_factors"])
            print(
                f"\n[portfolio] Monthly Rebalance FF4 (OOS net): "
                f"alpha={ff_monthly['alpha_annualized']*100:.2f}%  "
                f"t={ff_monthly['alpha_tstat']:.2f}  "
                f"beta_mkt={ff_monthly['beta_mkt']:.3f}"
            )

            ff_monthly_gross = ff4_regression(test_gross, frames["ff_factors"])
            print(
                f"[portfolio] Monthly Rebalance FF4 (OOS gross): "
                f"alpha={ff_monthly_gross['alpha_annualized']*100:.2f}%  "
                f"t={ff_monthly_gross['alpha_tstat']:.2f}  "
                f"beta_mkt={ff_monthly_gross['beta_mkt']:.3f}"
            )

        # Save results
        import json as _json
        (RESULTS_DIR / "monthly_rebalance_stats.json").write_text(
            _json.dumps(stats_monthly, indent=2, default=str)
        )
        monthly_bt.reset_index().to_parquet(
            RESULTS_DIR / "monthly_rebalance_daily.parquet",
            index=False,
        )
        print("[portfolio] Monthly rebalance results saved.")

    return {"qr": qr, "stats": stats, "ff": ff, "mkt": mkt}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="EarningsTextAlpha pipeline")
    ap.add_argument(
        "--stage", choices=["all", "data", "signals", "validate", "portfolio"], default="all"
    )
    ap.add_argument("--refresh", action="store_true", help="re-pull WRDS (ignore cache)")
    args = ap.parse_args(argv)

    _seed_everything()
    T0 = time.perf_counter()

    frames = stage_data(refresh=args.refresh)
    print(f"[main] data stage done @ {time.perf_counter()-T0:.1f}s")
    if args.stage == "data":
        return

    sigs = stage_signals(frames)
    print(f"[main] signals stage done @ {time.perf_counter()-T0:.1f}s")
    if args.stage == "signals":
        return

    val = stage_validate(frames, sigs)
    print(f"[main] validate stage done @ {time.perf_counter()-T0:.1f}s")
    if args.stage == "validate":
        return

    stage_portfolio(frames, val, sigs)
    print(f"[main] portfolio stage done @ {time.perf_counter()-T0:.1f}s")


if __name__ == "__main__":
    main()
