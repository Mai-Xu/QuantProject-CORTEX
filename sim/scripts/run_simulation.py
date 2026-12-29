"""Run the full CORTEX Track 2 experimental suite (World A/B/C_SYM/D_FB + stress tests + multi-seed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from cortex_sim.analytics import (
    check_rumor_reactions,
    compare_counterfactual,
    compute_stylized_facts,
    phase_summary_table,
    role_welfare_table,
)
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.plotting import generate_all_figures


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        ("World_A", SimulationConfig(seed=42, enable_futures=False, label="World_A_NoFutures")),
        ("World_B", SimulationConfig(seed=42, enable_futures=True, record_decisions=True, label="World_B_Baseline")),
        ("World_C_SYM", SimulationConfig(seed=42, enable_futures=True, symmetric_info=True, label="World_C_SymmetricInfo")),
        ("World_D_FB", SimulationConfig(seed=42, enable_futures=True, enable_capex_feedback=True, label="World_D_CapExFeedback")),
        ("Stress_Hike", SimulationConfig(seed=42, enable_futures=True, scenario="stress_hike_squeeze", label="Stress_Hike200bp")),
        ("Stress_Copper", SimulationConfig(seed=42, enable_futures=True, scenario="stress_copper_boom", label="Stress_CopperBoom")),
    ]

    results = {}
    for key, cfg in runs:
        print(f"Running {key} ({cfg.label})...", flush=True)
        res = SimulationEngine(cfg).run()
        results[key] = res
        print(
            f"  Done in {res.elapsed_sec:.2f}s | trades={res.total_trades:,} | "
            f"err={res.max_abs_conservation_err} | liqs={len(res.liquidations_df)}",
            flush=True,
        )

    wa = results["World_A"]
    wb = results["World_B"]
    wsym = results["World_C_SYM"]
    wfb = results["World_D_FB"]
    whike = results["Stress_Hike"]
    wcop = results["Stress_Copper"]

    # Save primary tables
    wb.daily_df.to_csv(out_dir / "world_b_daily.csv", index=False)
    wb.agent_summary_df.to_csv(out_dir / "world_b_agents.csv", index=False)
    wb.liquidations_df.to_csv(out_dir / "world_b_liquidations.csv", index=False)

    cf_df = compare_counterfactual(wa, wb)
    cf_df.to_csv(out_dir / "counterfactual_a_vs_b.csv", index=False)

    role_df = role_welfare_table(wb)
    role_df.to_csv(out_dir / "role_welfare_b.csv", index=False)

    phase_df = phase_summary_table(wb)
    phase_df.to_csv(out_dir / "phase_summary_b.csv", index=False)

    rumor_df = check_rumor_reactions(wb)
    rumor_df.to_csv(out_dir / "rumor_reactions_b.csv", index=False)

    facts_all = {k: compute_stylized_facts(r) for k, r in results.items() if k != "World_A"}

    # Multi-seed robustness check (5 seeds, World B)
    print("Running 5-seed robustness check (World B)...", flush=True)
    seed_rows = []
    for sd in (11, 22, 42, 77, 108):
        if sd == 42:
            rb = wb
            fb = facts_all["World_B"]
        else:
            rb = SimulationEngine(SimulationConfig(seed=sd, enable_futures=True, label=f"B_s{sd}")).run()
            fb = compute_stylized_facts(rb)
        seed_rows.append({
            "seed": sd,
            "trades": rb.total_trades,
            "avg_vol": fb["avg_daily_volume"],
            "m1_ann_vol": fb["m1_ann_vol"],
            "m1_kurt": fb["m1_excess_kurtosis"],
            "regime_flips": fb["regime_flips"],
            "mean_exp_basis": fb["mean_expiry_abs_basis_usd"],
            "best_lag": fb["best_lead_lag_days"],
            "total_liqs": fb["total_liquidations"],
            "conservation_err": rb.max_abs_conservation_err,
            "nc_lev_distressed": bool(rb.agent_summary_df.set_index("agent_id").loc["NC_LEV_HIGH", "distressed"]),
            "nc_lev_mc_days": int(rb.agent_summary_df.set_index("agent_id").loc["NC_LEV_HIGH", "margin_call_days"]),
            "retail_bankrupt": int(rb.agent_summary_df[rb.agent_summary_df["role"] == "RETAIL"]["bankrupt"].sum()),
        })
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(out_dir / "multiseed_robustness.csv", index=False)

    # Save summary JSON
    summary_payload = {
        "facts": facts_all,
        "multiseed": seed_rows,
        "stress_comparison": {
            "nc_lev_baseline": wb.agent_summary_df.set_index("agent_id").loc["NC_LEV_HIGH"].to_dict(),
            "nc_lev_hike": whike.agent_summary_df.set_index("agent_id").loc["NC_LEV_HIGH"].to_dict(),
            "p4_spot_max_baseline": float(wb.daily_df[(wb.daily_df["date"] >= "2025-10-01") & (wb.daily_df["date"] <= "2026-03-31")]["spot_true"].max()),
            "p4_spot_max_copper": float(wcop.daily_df[(wcop.daily_df["date"] >= "2025-10-01") & (wcop.daily_df["date"] <= "2026-03-31")]["spot_true"].max()),
            "spot_vol_baseline": float(wb.daily_df["spot_true"].pct_change().std() * np.sqrt(252)),
            "spot_vol_capex_fb": float(wfb.daily_df["spot_true"].pct_change().std() * np.sqrt(252)),
            "final_k_active_baseline": float(wb.daily_df["k_active"].iloc[-1]),
            "final_k_active_capex_fb": float(wfb.daily_df["k_active"].iloc[-1]),
        },
        "info_asymmetry_comparison": {
            "avg_m1_spread_asym": float(wb.daily_df["M1_spread"].mean()),
            "avg_m1_spread_sym": float(wsym.daily_df["M1_spread"].mean()),
            "mean_abs_basis_asym": float(wb.daily_df["basis_m1"].abs().mean()),
            "mean_abs_basis_sym": float(wsym.daily_df["basis_m1"].abs().mean()),
            "retail_pnl_asym": float(wb.agent_summary_df[wb.agent_summary_df["role"] == "RETAIL"]["futures_pnl"].sum()),
            "retail_pnl_sym": float(wsym.agent_summary_df[wsym.agent_summary_df["role"] == "RETAIL"]["futures_pnl"].sum()),
            "neocloud_fut_pnl_asym": float(wb.agent_summary_df[wb.agent_summary_df["role"] == "NEOCLOUD"]["futures_pnl"].sum()),
            "neocloud_fut_pnl_sym": float(wsym.agent_summary_df[wsym.agent_summary_df["role"] == "NEOCLOUD"]["futures_pnl"].sum()),
            "macro_fut_pnl_asym": float(wb.agent_summary_df[wb.agent_summary_df["role"] == "MACRO_FUND"]["futures_pnl"].sum()),
            "macro_fut_pnl_sym": float(wsym.agent_summary_df[wsym.agent_summary_df["role"] == "MACRO_FUND"]["futures_pnl"].sum()),
        },
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2, default=str)

    # Save decisions sample (excluding full prompt strings to keep compact)
    _drop = {"prompt", "system_prompt", "prefix_user", "suffix_user"}
    dec_compact = [{k: v for k, v in d.items() if k not in _drop} for d in wb.decisions]
    with (out_dir / "world_b_decisions.json").open("w", encoding="utf-8") as f:
        json.dump(dec_compact, f, ensure_ascii=False, indent=2)

    # Generate figures
    figs = generate_all_figures(out_dir / "figures", wa, wb, wsym, wfb, whike, wcop, cf_df, role_df, facts_all["World_B"])
    print(f"Generated {len(figs)} figures in {out_dir / 'figures'}")

    print("\n=== SUMMARY ===")
    print("Counterfactual A vs B:")
    print(cf_df[["agent_id", "pnl_world_a", "pnl_world_b", "futures_pnl_b", "variance_reduction_pct", "margin_call_days_b", "liquidations_b", "distressed_b"]].to_string(index=False))
    print("\nRole Welfare (World B):")
    print(role_df[["role", "futures_pnl", "physical_pnl", "futures_roi_pct", "fees_paid", "liquidations", "bankruptcies"]].to_string(index=False))
    print("\nMulti-Seed Robustness:")
    print(seed_df.to_string(index=False))


if __name__ == "__main__":
    main()
