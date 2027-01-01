"""Strict replay verification and cross-arm causal/institutional comparison toolkit for CORTEX v4.3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cortex_sim.agents.oracle import ReplayOracle
from cortex_sim.analytics import compute_stylized_facts, m1_liquidity_diagnostics
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.validation import audit_result


def verify_run_replay(out_dir: Path, arm: str, seed: int = 42, mode: str = "full") -> Dict[str, Any]:
    tag = f"v4_3_{arm}_s{seed}_{mode}"
    dec_path = out_dir / f"{tag}_decisions.json"
    daily_path = out_dir / f"{tag}_daily.csv"
    agents_path = out_dir / f"{tag}_agents.csv"

    rep = ReplayOracle(decisions_path=dec_path, strict=True)
    cfg = SimulationConfig.v4_3_preset(arm=arm, seed=seed, oracle=rep, record_decisions=False)
    res = SimulationEngine(cfg).run()
    rep.assert_complete()
    checks = audit_result(res)

    orig_daily = pd.read_csv(daily_path)
    orig_agents = pd.read_csv(agents_path).set_index("agent_id")
    rep_agents = res.agent_summary_df.set_index("agent_id")

    m1_diff = float(np.max(np.abs(orig_daily["M1_price"].to_numpy() - res.daily_df["M1_price"].to_numpy())))
    pnl_diff = float(np.max(np.abs(orig_agents["futures_pnl"].to_numpy() - rep_agents["futures_pnl"].to_numpy())))

    return {
        "arm": arm,
        "seed": seed,
        "out_dir": str(out_dir),
        "replay_hits": rep.hits,
        "replay_misses": rep.misses,
        "replay_unused": rep.unused,
        "conservation_err": res.max_abs_conservation_err,
        "audit_pass": all(checks.values()),
        "max_m1_price_diff": m1_diff,
        "max_futures_pnl_diff": pnl_diff,
        "exact_match": (m1_diff == 0.0 and pnl_diff < 1e-6 and all(checks.values())),
    }


def summarize_output_dir(out_dir: Path) -> Dict[str, Any]:
    val_files = list(out_dir.glob("*_validation.json"))
    if not val_files:
        raise FileNotFoundError(f"No validation JSON in {out_dir}")
    val = json.loads(val_files[0].read_text(encoding="utf-8"))
    tag = val_files[0].name.replace("_validation.json", "")
    df = pd.read_csv(out_dir / f"{tag}_daily.csv")
    ag = pd.read_csv(out_dir / f"{tag}_agents.csv").set_index("agent_id")
    labs = ["LAB_FRONTIER", "LAB_INFERENCE", "LAB_OPEN", "LAB_VIDEO"]
    ncs = ["NC_LEV_HIGH", "NC_MID_CONS", "NC_GIANT_LOW", "NC_SPEC_SMALL"]
    mms = ["MM_ALPHA", "MM_BETA", "MM_GAMMA"]

    return {
        "arm": val["arm"],
        "seed": val["seed"],
        "out_dir": out_dir.name,
        "gate_pass": val["gate_pass"],
        "fallbacks": val["fallbacks"],
        "invalid_responses": val["invalid_responses"],
        "wakeups": val["wakeups"],
        "elapsed_hours": val["elapsed_hours"],
        "spot_std": round(float(df["spot_true"].std()), 4),
        "scarcity_days": int((df["spot_true"] >= 4.50).sum()),
        "k_active_24end": round(float(df[df["date"] <= "2024-12-31"]["k_active"].iloc[-1]), 2),
        "avg_vol": round(float(df["total_volume"].mean()), 1),
        "avg_oi": round(float(df["total_oi"].mean()), 1),
        "spread_vol": int(df["spread_volume"].sum()),
        "m1_spread": round(float(df["M1_spread"].mean()), 4),
        "curve_spread": round(float(df["curve_avg_spread"].mean()), 4),
        "far_12_24_spread": round(float(df["far_12m_24m_avg_spread"].mean()), 4) if "far_12m_24m_avg_spread" in df and df["far_12m_24m_avg_spread"].notna().any() else None,
        "far_12_24_zvol_pct": round(float(df["far_12m_24m_zero_vol_frac"].mean() * 100.0), 1) if "far_12m_24m_zero_vol_frac" in df and df["far_12m_24m_zero_vol_frac"].notna().any() else None,
        "missing_m1_close": val["m1_liquidity"]["missing_at_close"],
        "exp_abs_gap": round(float(val["facts"].get("mean_expiry_abs_settlement_gap_usd") or 0.0), 4),
        "ret_ac1": round(float(val["facts"].get("ret_autocorr_1") or 0.0), 3),
        "bfly_gt_50c": val.get("bfly_gt_50c_days", 0),
        "total_liqs": int(df["liq_count"].sum()),
        "mm_sum_pnl": round(float(ag.loc[mms, "futures_pnl"].sum()), 0),
        "arb_basis_pnl": round(float(ag.loc["ARB_BASIS", "futures_pnl"]), 0),
        "pred_pnl": round(float(ag.loc["PREDATOR_APEX", "futures_pnl"]), 0),
        "nc_lev_bankrupt": bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_corp_insolv": bool(ag.loc["NC_LEV_HIGH", "corp_insolvent"]) if "corp_insolvent" in ag.columns else bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_exch_bankrupt": bool(ag.loc["NC_LEV_HIGH", "exchange_bankrupt"]) if "exchange_bankrupt" in ag.columns else bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_liqs": int(ag.loc["NC_LEV_HIGH", "liquidations"]),
        "nc_lev_mc_days": int(ag.loc["NC_LEV_HIGH", "margin_call_days"]),
        "nc_lev_distressed_mc": int(ag.loc["NC_LEV_HIGH", "distressed_mc_days"]) if "distressed_mc_days" in ag.columns else 0,
        "nc_lev_repo_mc": int(ag.loc["NC_LEV_HIGH", "repo_mc_days"]) if "repo_mc_days" in ag.columns else 0,
        "nc_giant_tot_pnl": round(float(ag.loc["NC_GIANT_LOW", "total_pnl"]), 0),
        "nc_giant_fines": round(float(ag.loc["NC_GIANT_LOW", "cum_surveillance_fines"]), 0) if "cum_surveillance_fines" in ag else 0.0,
        "lab_min_fut_eq": round(float(ag.loc[labs, "final_futures_equity"].min()), 0),
        "lab_phys_sum": round(float(ag.loc[labs, "physical_pnl"].sum()), 0),
        "nc_phys_sum": round(float(ag.loc[ncs, "physical_pnl"].sum()), 0),
        "manip_mean_bps": round(float(df["index_manip_bps"].abs().mean()), 1) if "index_manip_bps" in df else 0.0,
        "outlier_trimmed_days": int(df["outlier_trimmed"].sum()) if "outlier_trimmed" in df else 0,
        "pos_limit_rejections": int(df["pos_limit_rejections"].sum()) if "pos_limit_rejections" in df else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-replay", action="store_true")
    ap.add_argument("--all-runs", action="store_true", help="Include older superseded runs instead of latest per (arm, seed).")
    ap.add_argument("--outputs-root", default="outputs")
    args = ap.parse_args()

    out_root = ROOT / args.outputs_root
    all_dirs = sorted(p for p in out_root.glob("v4_3_*_full_*") if p.is_dir())
    if not all_dirs:
        print("No completed v4_3 full output directories found yet.")
        return

    paired = [(d, summarize_output_dir(d)) for d in all_dirs]
    if not args.all_runs:
        latest_by_key: Dict[tuple[str, int], tuple[Path, Dict[str, Any]]] = {}
        for d, r in paired:
            latest_by_key[(str(r["arm"]), int(r["seed"]))] = (d, r)
        paired = list(latest_by_key.values())

    dirs = [d for d, _ in paired]
    rows = [r for _, r in paired]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    if args.verify_replay:
        print("\n=== STRICT BIT-FOR-BIT REPLAY VERIFICATION ===")
        for d, r in zip(dirs, rows):
            rep = verify_run_replay(d, r["arm"], seed=r["seed"], mode="full")
            print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
