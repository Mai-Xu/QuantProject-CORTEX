"""Full 4-year multi-arm (and optional multi-seed) offline institutional verification matrix for CORTEX v4.3."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cortex_sim.analytics import compute_ifrs9_hedge_effectiveness, compute_stylized_facts, m1_liquidity_diagnostics
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.validation import audit_result

DEFAULT_ARMS = [
    "baseline_dfb",
    "nodfb",
    "warehouse_im_only",
    "warehouse_im_plus_vm_repo",
    "warehouse_loose",
    "cot_realtime",
    "cot_delayed_10d",
    "cot_opaque",
    "term_dense_monthly",
    "multigen_split",
    "multigen_naive",
    "manip_weak_gov",
    "manip_cortex_gov",
]


def _run_one(task: Tuple[str, int]) -> Dict[str, Any]:
    arm, seed = task
    t0 = time.perf_counter()
    cfg = SimulationConfig.v4_3_preset(arm=arm, seed=seed, record_decisions=False)
    res = SimulationEngine(cfg).run()
    checks = audit_result(res)
    facts = compute_stylized_facts(res)
    liq_diag = m1_liquidity_diagnostics(res.daily_df)
    df = res.daily_df
    ag = res.agent_summary_df.set_index("agent_id")

    labs = ["LAB_FRONTIER", "LAB_INFERENCE", "LAB_OPEN", "LAB_VIDEO"]
    ncs = ["NC_LEV_HIGH", "NC_MID_CONS", "NC_GIANT_LOW", "NC_SPEC_SMALL"]
    mms = ["MM_ALPHA", "MM_BETA", "MM_GAMMA"]

    # Compute quarterly hedge variance reduction (total vs physical std) across hedgers
    hedger_q_stds_tot, hedger_q_stds_phys = [], []
    for aid in labs + ncs:
        dt = np.asarray(res.agent_daily_total_pnl[aid], dtype=float)
        dp = np.asarray(res.agent_daily_phys_pnl[aid], dtype=float)
        n = (len(dt) // 63) * 63
        if n >= 126:
            hedger_q_stds_tot.append(float(dt[:n].reshape(-1, 63).sum(axis=1).std(ddof=1)))
            hedger_q_stds_phys.append(float(dp[:n].reshape(-1, 63).sum(axis=1).std(ddof=1)))
    avg_q_var_red = float(
        np.mean([1.0 - (t ** 2) / max(1e-6, p ** 2) for t, p in zip(hedger_q_stds_tot, hedger_q_stds_phys)]) * 100.0
    ) if hedger_q_stds_tot else 0.0

    # Per-hedger snapshot
    hedger_detail = {}
    for aid in ncs + labs:
        r = ag.loc[aid]
        hedger_detail[aid] = {
            "fut_eq": round(float(r["final_futures_equity"]), 0),
            "fut_pnl": round(float(r["futures_pnl"]), 0),
            "phys_pnl": round(float(r["physical_pnl"]), 0),
            "op_cash": round(float(r["final_op_cash"]), 0),
            "cred_drawn": round(float(r["final_credit_drawn"]), 0),
            "repo_drawn": round(float(r["final_wh_repo_drawn"]), 0),
            "sharpe": round(float(r["sharpe_total"]), 2),
            "mdd_f": round(float(r["max_dd_futures"]), 3),
            "liqs": int(r["liquidations"]),
            "mc_days": int(r["margin_call_days"]),
            "distressed_mc": int(r["distressed_mc_days"]) if "distressed_mc_days" in r else 0,
            "repo_mc": int(r["repo_mc_days"]) if "repo_mc_days" in r else 0,
            "cov_b": int(r["covenant_breaches"]),
            "restr": int(r["restructurings"]),
            "bankrupt": bool(r["bankrupt"]),
            "corp_insolv": bool(r["corp_insolvent"]) if "corp_insolvent" in r else bool(r["bankrupt"]),
            "exch_bk": bool(r["exchange_bankrupt"]) if "exchange_bankrupt" in r else bool(r["bankrupt"]),
            "fines": round(float(r["cum_surveillance_fines"]), 0),
        }

    return {
        "arm": arm,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "audit_pass": all(checks.values()),
        "failed_checks": [k for k, v in checks.items() if not v],
        "conservation_err": res.max_abs_conservation_err,
        "spot_std": round(float(df["spot_true"].std()), 4),
        "scarcity_days_ge_4_5": int((df["spot_true"] >= 4.50).sum()),
        "k_active_2024_end": round(float(df[df["date"] <= "2024-12-31"]["k_active"].iloc[-1]), 2),
        "avg_vol": round(float(df["total_volume"].mean()), 1),
        "avg_oi": round(float(df["total_oi"].mean()), 1),
        "spread_vol": int(df["spread_volume"].sum()),
        "m1_spread_usd": round(float(df["M1_spread"].mean()), 4),
        "curve_avg_spread": round(float(df["curve_avg_spread"].mean()), 4),
        "curve_zero_vol_pct": round(float(df["curve_zero_vol_frac"].mean() * 100.0), 1),
        "far_12_24_spread": round(float(df["far_12m_24m_avg_spread"].mean()), 4) if df["far_12m_24m_avg_spread"].notna().any() else None,
        "far_12_24_zvol_pct": round(float(df["far_12m_24m_zero_vol_frac"].mean() * 100.0), 1) if df["far_12m_24m_zero_vol_frac"].notna().any() else None,
        "missing_m1_close": liq_diag["missing_at_close"],
        "exp_abs_gap": round(float(facts["mean_expiry_abs_settlement_gap_usd"] or 0.0), 4),
        "exp_abs_basis": round(float(facts["mean_expiry_abs_basis_usd"]), 4),
        "ret_ac1": round(float(facts["ret_autocorr_1"]), 3),
        "bfly_gt_20c": int((df["butterfly_q1"].abs() > 0.20).sum()),
        "bfly_gt_50c": int((df["butterfly_q1"].abs() > 0.50).sum()),
        "max_abs_bfly": round(float(df["butterfly_q1"].abs().max()), 3),
        "total_liqs": int(df["liq_count"].sum()),
        "if_end": round(float(df["insurance_fund"].iloc[-1]), 0),
        "mm_sum_pnl": round(float(ag.loc[mms, "futures_pnl"].sum()), 0),
        "arb_basis_pnl": round(float(ag.loc["ARB_BASIS", "futures_pnl"]), 0),
        "macro_sum_pnl": round(float(ag.loc[["FUND_MACRO_A", "FUND_MACRO_B"], "futures_pnl"].sum()), 0),
        "cta_sum_pnl": round(float(ag.loc[["CTA_TREND_FAST", "CTA_TREND_SLOW"], "futures_pnl"].sum()), 0),
        "pred_pnl": round(float(ag.loc["PREDATOR_APEX", "futures_pnl"]), 0),
        "nc_lev_bankrupt": bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_corp_insolv": bool(ag.loc["NC_LEV_HIGH", "corp_insolvent"]) if "corp_insolvent" in ag.columns else bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_exch_bk": bool(ag.loc["NC_LEV_HIGH", "exchange_bankrupt"]) if "exchange_bankrupt" in ag.columns else bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_liqs": int(ag.loc["NC_LEV_HIGH", "liquidations"]),
        "nc_lev_mc_days": int(ag.loc["NC_LEV_HIGH", "margin_call_days"]),
        "nc_lev_distressed_mc": int(ag.loc["NC_LEV_HIGH", "distressed_mc_days"]) if "distressed_mc_days" in ag.columns else 0,
        "nc_lev_repo_mc": int(ag.loc["NC_LEV_HIGH", "repo_mc_days"]) if "repo_mc_days" in ag.columns else 0,
        "nc_lev_cov_b": int(ag.loc["NC_LEV_HIGH", "covenant_breaches"]),
        "nc_giant_tot_pnl": round(float(ag.loc["NC_GIANT_LOW", "total_pnl"]), 0),
        "nc_giant_fut_pnl": round(float(ag.loc["NC_GIANT_LOW", "futures_pnl"]), 0),
        "nc_giant_fines": round(float(ag.loc["NC_GIANT_LOW", "cum_surveillance_fines"]), 0),
        "lab_min_fut_eq": round(float(ag.loc[labs, "final_futures_equity"].min()), 0),
        "avg_hedger_q_var_red_pct": round(avg_q_var_red, 2),
        "ifrs9_21d_r2": compute_ifrs9_hedge_effectiveness(df, horizon_days=21)["r2"],
        "manip_max_bps": round(float(df["index_manip_bps"].abs().max()), 1),
        "manip_mean_bps": round(float(df["index_manip_bps"].abs().mean()), 1),
        "outlier_trimmed_days": int(df["outlier_trimmed"].sum()),
        "pos_limit_rejections": int(df["pos_limit_rejections"].sum()),
        "hedgers": hedger_detail,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="outputs/v4_3_offline_matrix.json")
    args = ap.parse_args()

    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    tasks = [(arm, s) for s in seeds for arm in arms]

    t0 = time.perf_counter()
    if args.jobs <= 1 or len(tasks) == 1:
        rows = [_run_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as pool:
            rows = list(pool.map(_run_one, tasks))

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "hedgers"} for r in rows])
    print(f"\n=== CORTEX v4.3 OFFLINE MATRIX ({len(rows)} runs in {time.perf_counter() - t0:.1f}s) ===")
    cols1 = ["arm", "seed", "audit_pass", "avg_vol", "curve_avg_spread", "far_12_24_spread", "far_12_24_zvol_pct", "missing_m1_close", "exp_abs_gap", "ret_ac1", "bfly_gt_50c", "total_liqs"]
    print(df[cols1].to_string(index=False))
    print("\n=== WELFARE, MG EFFECT & INSTITUTIONAL SIGNALS ===")
    cols2 = ["arm", "seed", "mm_sum_pnl", "arb_basis_pnl", "pred_pnl", "nc_lev_bankrupt", "nc_lev_mc_days", "nc_lev_cov_b", "lab_min_fut_eq", "avg_hedger_q_var_red_pct", "nc_giant_tot_pnl", "manip_mean_bps", "outlier_trimmed_days", "pos_limit_rejections"]
    print(df[cols2].to_string(index=False))

    # Print detailed hedger table for baseline_dfb (seed 42)
    b0 = next((r for r in rows if r["arm"] == "baseline_dfb"), rows[0])
    print(f"\n=== CORPORATE FINANCES DETAIL [{b0['arm']} seed={b0['seed']}] ===")
    hdf = pd.DataFrame(b0["hedgers"]).T
    print(hdf.to_string())


if __name__ == "__main__":
    main()
