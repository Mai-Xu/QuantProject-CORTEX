"""Generate master summary tables and publication-grade figures for the CORTEX v4.3 12-arm LLM + 65-run multi-seed study."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cortex_sim.analytics import compute_ifrs9_hedge_effectiveness

OUT_ROOT = ROOT / "outputs"
FIG_DIR = OUT_ROOT / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ARMS_ORDERED = [
    "baseline_dfb",
    "nodfb",
    "term_dense_monthly",
    "warehouse_im_only",
    "warehouse_im_plus_vm_repo",
    "warehouse_loose",
    "cot_realtime",
    "cot_opaque",
    "multigen_split",
    "multigen_naive",
    "manip_weak_gov",
    "manip_cortex_gov",
]

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "emerald": "#2E8B57",
    "coral": "#D95F43",
    "crimson": "#B22222",
    "amber": "#D99B26",
    "slate": "#5B6C7D",
    "purple": "#6B4C9A",
    "light_bg": "#F8FAFC",
}

plt.rcParams.update({
    "text.parse_math": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
})


def load_arm_bundle(arm: str, seed: int = 42) -> Dict[str, Any]:
    matches = sorted(p for p in OUT_ROOT.glob(f"v4_3_{arm}_s{seed}_full_*") if p.is_dir())
    if not matches:
        raise FileNotFoundError(f"No completed output directory found for arm={arm}")
    out_dir = matches[-1]
    tag = f"v4_3_{arm}_s{seed}_full"
    val = json.loads((out_dir / f"{tag}_validation.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(out_dir / f"{tag}_daily.csv")
    daily["dt"] = pd.to_datetime(daily["date"])
    agents = pd.read_csv(out_dir / f"{tag}_agents.csv").set_index("agent_id")
    decs = json.loads((out_dir / f"{tag}_decisions.json").read_text(encoding="utf-8"))
    return {
        "arm": arm,
        "out_dir": out_dir,
        "val": val,
        "daily": daily,
        "agents": agents,
        "decs": decs,
    }


def extract_arm_row(b: Dict[str, Any]) -> Dict[str, Any]:
    val = b["val"]
    df = b["daily"]
    ag = b["agents"]
    decs = b["decs"]
    labs = ["LAB_FRONTIER", "LAB_INFERENCE", "LAB_OPEN", "LAB_VIDEO"]
    ncs = ["NC_LEV_HIGH", "NC_MID_CONS", "NC_GIANT_LOW", "NC_SPEC_SMALL"]
    mms = ag.index[ag["role"] == "MARKET_MAKER"].tolist()
    arbs = ag.index[ag["role"] == "ARBITRAGEUR"].tolist()
    macros = ag.index[ag["role"] == "MACRO_FUND"].tolist()
    ctas = ag.index[ag["role"] == "CTA"].tolist()

    pred_decs = [d for d in decs if d["agent_id"] == "PREDATOR_APEX"]
    pred_cot_triggers = sum(1 for d in pred_decs if d.get("trigger") == "COT_CROWDING")
    pred_squeezes = sum(1 for d in pred_decs if d.get("predator_mode") in ("SQUEEZE_LONG", "SQUEEZE_SHORT"))
    giant_decs = [d for d in decs if d["agent_id"] == "NC_GIANT_LOW"]
    giant_skew_cnt = sum(
        1 for d in giant_decs
        if isinstance(d.get("giant_action"), dict) and abs(float(d["giant_action"].get("spot_quote_skew", 0.0))) > 1e-6
    )
    giant_withhold_cnt = sum(
        1 for d in giant_decs
        if isinstance(d.get("giant_action"), dict) and abs(float(d["giant_action"].get("capacity_withholding", 0.0))) > 1e-6
    )

    return {
        "arm": b["arm"],
        "out_dir": b["out_dir"].name,
        "gate_pass": bool(val["gate_pass"]),
        "fallbacks": int(val["fallbacks"]),
        "invalid_responses": int(val["invalid_responses"]),
        "wakeups": int(val["wakeups"]),
        "api_calls": int(val["usage"]["api_calls"]),
        "elapsed_hours": float(val["elapsed_hours"]),
        "conservation_err": int(val["max_abs_conservation_err"]),
        "total_trades": int(val["total_trades"]),
        "avg_vol": round(float(val["facts"]["avg_daily_volume"]), 1),
        "avg_oi": round(float(val["facts"]["avg_open_interest"]), 1),
        "spread_vol": int(val["spread_volume"]),
        "curve_spread": round(float(val["curve_avg_spread_usd"]), 4),
        "curve_zvol_pct": round(float(val["curve_zero_vol_frac"]) * 100.0, 2),
        "far_spread": round(float(val["far_12m_24m_avg_spread_usd"]), 4),
        "far_zvol_pct": round(float(val["far_12m_24m_zero_vol_frac"]) * 100.0, 2),
        "missing_m1_close": int(val["m1_liquidity"]["missing_at_close"]),
        "exp_gap_mean": round(float(val["facts"]["mean_expiry_abs_settlement_gap_usd"]), 4),
        "exp_gap_max": round(float(val["facts"]["max_expiry_abs_settlement_gap_usd"]), 4),
        "mean_abs_basis": round(float(val["facts"]["mean_abs_basis_usd"]), 4),
        "bfly_gt_50c": int(val["bfly_gt_50c_days"]),
        "total_liqs": int(val["facts"]["total_liquidations"]),
        "spot_mean": round(float(df["spot_true"].mean()), 4),
        "spot_std": round(float(df["spot_true"].std()), 4),
        "spot_max": round(float(df["spot_true"].max()), 4),
        "scarcity_days_450": int((df["spot_true"] >= 4.50).sum()),
        "util_mean": round(float(df["utilization"].mean()), 4),
        "util_std": round(float(df["utilization"].std()), 4),
        "crunch_days_90": int((df["utilization"] >= 0.90).sum()),
        "k_active_end": round(float(df["k_active"].iloc[-1]), 2),
        "idx_spot_abs_diff": round(float((df["spot_index"] - df["spot_true"]).abs().mean()), 4),
        "nc_fut_pnl": round(float(ag.loc[ncs, "futures_pnl"].sum()), 0),
        "nc_phys_pnl": round(float(ag.loc[ncs, "physical_pnl"].sum()), 0),
        "nc_tot_pnl": round(float(ag.loc[ncs, "total_pnl"].sum()), 0),
        "nc_bankrupt_cnt": int(ag.loc[ncs, "bankrupt"].sum()),
        "nc_mc_days": int(ag.loc[ncs, "margin_call_days"].sum()),
        "nc_lev_bankrupt": bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_corp_insolvent": bool(ag.loc["NC_LEV_HIGH", "corp_insolvent"]) if "corp_insolvent" in ag.columns else bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_exch_bankrupt": bool(ag.loc["NC_LEV_HIGH", "exchange_bankrupt"]) if "exchange_bankrupt" in ag.columns else bool(ag.loc["NC_LEV_HIGH", "bankrupt"]),
        "nc_lev_restr": int(ag.loc["NC_LEV_HIGH", "restructurings"]),
        "nc_lev_mc_days": int(ag.loc["NC_LEV_HIGH", "margin_call_days"]),
        "nc_lev_distressed_mc_days": int(ag.loc["NC_LEV_HIGH", "distressed_mc_days"]) if "distressed_mc_days" in ag.columns else 0,
        "nc_lev_repo_mc_days": int(ag.loc["NC_LEV_HIGH", "repo_mc_days"]) if "repo_mc_days" in ag.columns else 0,
        "nc_lev_tot_pnl": round(float(ag.loc["NC_LEV_HIGH", "total_pnl"]), 0),
        "nc_giant_fut_pnl": round(float(ag.loc["NC_GIANT_LOW", "futures_pnl"]), 0),
        "nc_giant_tot_pnl": round(float(ag.loc["NC_GIANT_LOW", "total_pnl"]), 0),
        "lab_fut_pnl": round(float(ag.loc[labs, "futures_pnl"].sum()), 0),
        "lab_phys_pnl": round(float(ag.loc[labs, "physical_pnl"].sum()), 0),
        "lab_tot_pnl": round(float(ag.loc[labs, "total_pnl"].sum()), 0),
        "lab_bankrupt_cnt": int(ag.loc[labs, "bankrupt"].sum()),
        "ifrs9_21d_r2": compute_ifrs9_hedge_effectiveness(df, horizon_days=21)["r2"],
        "mm_pnl": round(float(ag.loc[mms, "futures_pnl"].sum()), 0),
        "arb_pnl": round(float(ag.loc[arbs, "futures_pnl"].sum()), 0),
        "macro_pnl": round(float(ag.loc[macros, "futures_pnl"].sum()), 0),
        "cta_pnl": round(float(ag.loc[ctas, "futures_pnl"].sum()), 0),
        "pred_pnl": round(float(ag.loc["PREDATOR_APEX", "futures_pnl"]), 0),
        "pred_sharpe": round(
            float(
                ag.loc[
                    "PREDATOR_APEX",
                    "sharpe_total" if "sharpe_total" in ag.columns else ("sharpe" if "sharpe" in ag.columns else "futures_sharpe"),
                ]
            ),
            3,
        ) if any(c in ag.columns for c in ("sharpe_total", "sharpe", "futures_sharpe")) else 0.0,
        "pred_wakeups": len(pred_decs),
        "pred_cot_triggers": pred_cot_triggers,
        "pred_squeezes": pred_squeezes,
        "giant_wakeups": len(giant_decs),
        "giant_skew_cnt": giant_skew_cnt,
        "giant_withhold_cnt": giant_withhold_cnt,
        "manip_days": int((df["index_manip_bps"].abs() > 1.0).sum()),
        "manip_mean_bps": round(float(df["index_manip_bps"].abs().mean()), 2),
        "manip_max_bps": round(float(df["index_manip_bps"].abs().max()), 1),
        "outlier_trimmed_days": int(df["outlier_trimmed"].sum()),
        "pos_limit_rejections": int(df["pos_limit_rejections"].sum()),
        "final_insurance_fund": round(float(val["facts"]["final_insurance_fund"]), 2),
    }


def plot_fig1_dfb_vs_nodfb(bundles: Dict[str, Any], summary_df: pd.DataFrame) -> Path:
    dfb = bundles["baseline_dfb"]["daily"]
    nodfb = bundles["nodfb"]["daily"]
    r_dfb = summary_df.loc["baseline_dfb"]
    r_no = summary_df.loc["nodfb"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    fig.suptitle(
        "CORTEX v4.3 (Full DeepSeek-R1 LLM): Futures-to-Real-Economy Stabilization (DFB vs No-DFB)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Panel A: Spot True Trajectory
    ax = axes[0, 0]
    scarcity_pct = (r_dfb["scarcity_days_450"] - r_no["scarcity_days_450"]) / max(1.0, float(r_no["scarcity_days_450"])) * 100.0
    ax.plot(nodfb["dt"], nodfb["spot_true"], color=PALETTE["coral"], lw=1.6, alpha=0.88, label=f"No-DFB (std=${r_no['spot_std']:.2f}, max=${r_no['spot_max']:.2f})")
    ax.plot(dfb["dt"], dfb["spot_true"], color=PALETTE["navy"], lw=1.8, label=f"Baseline DFB (std=${r_dfb['spot_std']:.2f}, max=${r_dfb['spot_max']:.2f})")
    ax.axhline(4.50, color=PALETTE["crimson"], ls=":", lw=1.2, label="Scarcity Threshold ($4.50/GPU-hr)")
    ax.fill_between(nodfb["dt"], 4.50, np.maximum(4.50, nodfb["spot_true"]), color=PALETTE["coral"], alpha=0.14)
    ax.set_title(f"A. Physical Spot Price & Scarcity ({scarcity_pct:+.1f}% Scarcity Days)")
    ax.set_ylabel("GPU Spot Price ($/GPU-hr)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel B: Utilization & Crunch Days
    ax = axes[0, 1]
    crunch_pct = (r_dfb["crunch_days_90"] - r_no["crunch_days_90"]) / max(1.0, float(r_no["crunch_days_90"])) * 100.0
    ax.plot(nodfb["dt"], nodfb["utilization"] * 100, color=PALETTE["coral"], lw=1.5, alpha=0.85, label=f"No-DFB (≥90% crunch: {int(r_no['crunch_days_90'])}d)")
    ax.plot(dfb["dt"], dfb["utilization"] * 100, color=PALETTE["teal"], lw=1.8, label=f"Baseline DFB (≥90% crunch: {int(r_dfb['crunch_days_90'])}d)")
    ax.axhline(90.0, color=PALETTE["crimson"], ls=":", lw=1.2, label="Severe Crunch (90% Utilization)")
    ax.set_title(f"B. GPU Fleet Utilization ({crunch_pct:+.1f}% Severe Crunch Days)")
    ax.set_ylabel("Fleet Utilization (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel C: AI Lab Welfare & Survival
    ax = axes[1, 0]
    labs = ["LAB_FRONTIER", "LAB_INFERENCE", "LAB_OPEN", "LAB_VIDEO"]
    ag_dfb = bundles["baseline_dfb"]["agents"].loc[labs]
    ag_no = bundles["nodfb"]["agents"].loc[labs]
    no_bk_n = int(ag_no["bankrupt"].sum())
    dfb_bk_n = int(ag_dfb["bankrupt"].sum())
    lab_swing_m = (r_dfb["lab_tot_pnl"] - r_no["lab_tot_pnl"]) / 1e6
    x = np.arange(len(labs))
    w = 0.36
    b1 = ax.bar(x - w / 2, ag_no["total_pnl"] / 1e6, width=w, color=PALETTE["coral"], label=f"No-DFB ({no_bk_n}/4 Bankrupt)")
    b2 = ax.bar(x + w / 2, ag_dfb["total_pnl"] / 1e6, width=w, color=PALETTE["navy"], label=f"Baseline DFB ({dfb_bk_n}/4 Bankrupt)")
    ax.axhline(0, color="#334155", lw=0.9)
    for i, lab in enumerate(labs):
        if bool(ag_no.loc[lab, "bankrupt"]):
            val = ag_no.loc[lab, "total_pnl"] / 1e6
            ax.text(i - w / 2, val - 1.1, "BANKRUPT", ha="center", va="top", fontsize=7.5, fontweight="bold", color=PALETTE["crimson"])
    ax.set_xticks(x)
    ax.set_xticklabels(["Frontier", "Inference", "Open", "Video"])
    ax.set_ylabel("4-Year Total Corporate PnL ($M)")
    ax.set_title(f"C. AI Lab Solvency & Welfare ({lab_swing_m:+.2f}M USD Combined Swing)")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel D: Ecosystem Depth & Stabilization Summary
    ax = axes[1, 1]
    metrics = ["Scarcity Days\n(≥$4.50)", "Crunch Days\n(≥90% Util)", "Avg Daily\nVolume", "Avg Open\nInterest (/10)"]
    v_no = [r_no["scarcity_days_450"], r_no["crunch_days_90"], r_no["avg_vol"], r_no["avg_oi"] / 10.0]
    v_dfb = [r_dfb["scarcity_days_450"], r_dfb["crunch_days_90"], r_dfb["avg_vol"], r_dfb["avg_oi"] / 10.0]
    xm = np.arange(len(metrics))
    ax.bar(xm - w / 2, v_no, width=w, color=PALETTE["coral"], label="No-DFB")
    ax.bar(xm + w / 2, v_dfb, width=w, color=PALETTE["emerald"], label="Baseline DFB")
    for i in range(len(metrics)):
        pct = (v_dfb[i] - v_no[i]) / max(1e-9, v_no[i]) * 100.0
        ymax = max(v_no[i], v_dfb[i])
        ax.text(i, ymax + 35, f"{pct:+.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=PALETTE["navy"])
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, max(max(v_no), max(v_dfb)) * 1.18)
    ax.set_title("D. Real-Economy Stability & Market Depth Gains")
    ax.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = FIG_DIR / "fig1_dfb_vs_nodfb_real_economy.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig2_m1_m4(summary_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    fig.suptitle(
        "Mechanisms M1 (Term Cadence) & M4 (Multi-Gen GPU Basket): Liquidity vs Hedge Integrity",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Panel A: M1 Liquidity Collapse
    ax = axes[0, 0]
    arms_m1 = ["baseline_dfb", "term_dense_monthly"]
    labels_m1 = ["Sparse Quarterly\n(10 Contracts)", "Dense Monthly\n(24 Contracts)"]
    r0, r1 = summary_df.loc[arms_m1[0]], summary_df.loc[arms_m1[1]]
    cats = ["Avg Daily\nVolume", "Spread Vol\n(/250)", "Curve Spread\n(¢ × 100)", "Far 12-24m\nDead (%) ×10"]
    y0 = [r0["avg_vol"], r0["spread_vol"] / 250.0, r0["curve_spread"] * 10000 / 100.0 * 10, r0["far_zvol_pct"] * 10]
    # Cleaner normalized dual-bar: plot exact metrics on 2 clean subplots instead of scaling hacks!
    ax.clear()
    x = np.arange(2)
    w = 0.34
    bars1 = ax.bar(x - w / 2, [r0["avg_vol"], r1["avg_vol"]], width=w, color=[PALETTE["navy"], PALETTE["coral"]], label="Avg Daily Volume")
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + w / 2, [r0["far_zvol_pct"], r1["far_zvol_pct"]], width=w, color=[PALETTE["teal"], PALETTE["crimson"]], alpha=0.82, label="Far 12-24m Zero-Vol (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_m1)
    ax.set_ylabel("Avg Daily Volume (contracts)", color=PALETTE["navy"])
    ax2.set_ylabel("Far 12-24m Dead Sessions (%)", color=PALETTE["crimson"])
    ax.set_ylim(0, max(r0["avg_vol"], r1["avg_vol"]) * 1.25 + 50)
    ax2.set_ylim(0, max(r0["far_zvol_pct"], r1["far_zvol_pct"]) * 1.30 + 5)
    vol_chg = (r1["avg_vol"] - r0["avg_vol"]) / max(1.0, float(r0["avg_vol"])) * 100.0
    zvol_mult = float(r1["far_zvol_pct"]) / max(0.1, float(r0["far_zvol_pct"]))
    ax.text(0 - w / 2, r0["avg_vol"] + 25, f"{r0['avg_vol']:.0f}", ha="center", fontweight="bold")
    ax.text(1 - w / 2, r1["avg_vol"] + 25, f"{r1['avg_vol']:.0f}\n({vol_chg:+.1f}%)", ha="center", fontweight="bold", color=PALETTE["crimson"])
    ax2.text(0 + w / 2, r0["far_zvol_pct"] + 1.5, f"{r0['far_zvol_pct']:.1f}%", ha="center", fontweight="bold")
    ax2.text(1 + w / 2, r1["far_zvol_pct"] + 1.5, f"{r1['far_zvol_pct']:.1f}%\n({zvol_mult:.1f}×)", ha="center", fontweight="bold", color=PALETTE["crimson"])
    ax.set_title("A. M1 Term Cadence: Volume & Far-Tenor Dead-Book Rate")

    # Panel B: M1 Spreads, Expiry Gap, Kinks, Predator Extraction
    ax = axes[0, 1]
    m1_cats = ["Curve Spread\n(cents)", "Expiry Gap\n(cents)", "|Bfly|>$0.50\n(days)", "Predator PnL\n($M)"]
    v_sp = [r0["curve_spread"] * 100, r0["exp_gap_mean"] * 100, r0["bfly_gt_50c"], r0["pred_pnl"] / 1e6]
    v_dm = [r1["curve_spread"] * 100, r1["exp_gap_mean"] * 100, r1["bfly_gt_50c"], r1["pred_pnl"] / 1e6]
    xm = np.arange(len(m1_cats))
    ax.bar(xm - w / 2, v_sp, width=w, color=PALETTE["navy"], label="Sparse Quarterly (Baseline)")
    ax.bar(xm + w / 2, v_dm, width=w, color=PALETTE["coral"], label="Dense Monthly (24m)")
    ax.axhline(0, color="#334155", lw=0.9)
    for i in range(len(m1_cats)):
        ax.text(i - w / 2, v_sp[i] + (0.4 if v_sp[i] >= 0 else -1.1), f"{v_sp[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, v_dm[i] + (0.4 if v_dm[i] >= 0 else -1.1), f"{v_dm[i]:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(m1_cats)
    y_lo = min(min(v_sp), min(v_dm), 0.0) - 3.0
    y_hi = max(max(v_sp), max(v_dm)) * 1.22 + 2.0
    ax.set_ylim(y_lo, y_hi)
    ax.set_title("B. M1 Market Quality Degradation & Predatory Extraction")
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel C: M4 Multi-Gen Triangle — Liquidity vs Benchmark Basis Error
    ax = axes[1, 0]
    m4_arms = ["baseline_dfb", "multigen_split", "multigen_naive"]
    m4_lbls = ["CF-Unified\n(Baseline)", "Split Models\n(G1_* + G2_*)", "Naive 50/50\nStatic Merge"]
    vols = [summary_df.loc[a, "avg_vol"] for a in m4_arms]
    zvols = [summary_df.loc[a, "far_zvol_pct"] for a in m4_arms]
    x3 = np.arange(3)
    ax.bar(x3 - w / 2, vols, width=w, color=[PALETTE["emerald"], PALETTE["coral"], PALETTE["amber"]], label="Avg Daily Volume")
    ax2 = ax.twinx()
    ax2.bar(x3 + w / 2, zvols, width=w, color=[PALETTE["navy"], PALETTE["crimson"], PALETTE["slate"]], alpha=0.8, label="Far 12-24m Dead (%)")
    ax.set_xticks(x3)
    ax.set_xticklabels(m4_lbls)
    ax.set_ylabel("Avg Daily Volume (contracts)", color=PALETTE["navy"])
    ax2.set_ylabel("Far 12-24m Dead Sessions (%)", color=PALETTE["crimson"])
    ax.set_ylim(0, 1550)
    ax2.set_ylim(0, 68)
    for i in range(3):
        ax.text(i - w / 2, vols[i] + 25, f"{vols[i]:.0f}", ha="center", fontweight="bold", fontsize=8.5)
        ax2.text(i + w / 2, zvols[i] + 1.5, f"{zvols[i]:.1f}%", ha="center", fontweight="bold", fontsize=8.5)
    ax.set_title("C. M4 Multi-Gen Triangle: Orderbook Depth vs Fragmentation")

    # Panel D: M4 Multi-Gen Triangle — Basis Distortion & Neocloud Solvency Collapse
    ax = axes[1, 1]
    nc_pnls = [summary_df.loc[a, "nc_tot_pnl"] / 1e6 for a in m4_arms]
    idx_err = [summary_df.loc[a, "idx_spot_abs_diff"] * 100 for a in m4_arms]  # cents
    bk_cnts = [int(summary_df.loc[a, "nc_bankrupt_cnt"]) for a in m4_arms]
    ax.bar(x3 - w / 2, nc_pnls, width=w, color=[PALETTE["emerald"], PALETTE["amber"], PALETTE["crimson"]], label="Neocloud 4-Firm Total PnL ($M)")
    ax.axhline(0, color="#334155", lw=0.9)
    ax2 = ax.twinx()
    ax2.bar(x3 + w / 2, idx_err, width=w, color=PALETTE["purple"], alpha=0.78, label="|Spot Index - True Spot| (¢)")
    ax.set_xticks(x3)
    ax.set_xticklabels(m4_lbls)
    ax.set_ylabel("Neocloud Combined Total PnL ($M)")
    ax2.set_ylabel("Mean |Spot Index - True Spot| (cents)", color=PALETTE["purple"])
    ax.set_ylim(-48, 14)
    ax2.set_ylim(0, 66)
    for i in range(3):
        off = 1.2 if nc_pnls[i] >= 0 else -1.8
        va = "bottom" if nc_pnls[i] >= 0 else "top"
        ax.text(i - w / 2, nc_pnls[i] + off, f"${nc_pnls[i]:+.1f}M\n({bk_cnts[i]} bk)", ha="center", va=va, fontsize=8.5, fontweight="bold")
        ax2.text(i + w / 2, idx_err[i] + 1.5, f"{idx_err[i]:.1f}¢", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["purple"])
    ax.set_title("D. M4 Naive-Merge Basis Blowup (8×) & Neocloud Collapse")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = FIG_DIR / "fig2_m1_m4_liquidity_and_multigen.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig3_m2_collateral(summary_df: pd.DataFrame, offline_df: pd.DataFrame) -> Path:
    m2_arms = ["baseline_dfb", "warehouse_im_only", "warehouse_im_plus_vm_repo", "warehouse_loose"]
    m2_lbls = ["Pure Cash\n(none)", "IM Only\n(75% IM,\nNo Repo)", "IM + Repo\n(CORTEX\nHaircut)", "Loose\n(92% IM,\n85% MM)"]
    x = np.arange(4)

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2))
    fig.suptitle(
        "Mechanism M2 — 4-Point Warehouse-Receipt Collateral Ladder (Full DeepSeek-R1 LLM + 5-Seed Offline Matrix)",
        fontsize=13.0, fontweight="bold", y=1.01,
    )

    # Panel A: NC_LEV_HIGH Bankruptcy Rate (5-Seed Offline + Full LLM indicator)
    ax = axes[0]
    off_bk = [offline_df[offline_df["arm"] == a]["nc_lev_bankrupt"].mean() * 100.0 for a in m2_arms]
    llm_bk = [100.0 if summary_df.loc[a, "nc_lev_bankrupt"] else 0.0 for a in m2_arms]
    w = 0.36
    ax.bar(x - w / 2, off_bk, width=w, color=PALETTE["slate"], alpha=0.85, label="5-Seed Offline Rate (%)")
    ax.bar(x + w / 2, llm_bk, width=w, color=[PALETTE["crimson"], PALETTE["coral"], PALETTE["emerald"], PALETTE["amber"]], label="Full LLM (0% = Survived)")
    for i in range(4):
        ax.text(i - w / 2, off_bk[i] + 2.5, f"{off_bk[i]:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
        txt = "SURVIVED" if llm_bk[i] == 0 else "BK"
        col = PALETTE["emerald"] if llm_bk[i] == 0 else PALETTE["crimson"]
        ax.text(i + w / 2, max(llm_bk[i], 4) + 2.5, txt, ha="center", fontsize=7.8, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(m2_lbls, fontsize=8.5)
    ax.set_ylim(0, 125)
    ax.set_ylabel("NC_LEV_HIGH Bankruptcy Rate (%)")
    ax.set_title("A. Metallgesellschaft Solvency Rescue")
    ax.legend(loc="upper right", fontsize=8)

    # Panel B: Margin Call Days & Liquidations (Full LLM)
    ax = axes[1]
    mc_days = [int(summary_df.loc[a, "nc_lev_mc_days"]) for a in m2_arms]
    liqs = [int(summary_df.loc[a, "total_liqs"]) for a in m2_arms]
    ax.bar(x - w / 2, mc_days, width=w, color=PALETTE["coral"], label="NC_LEV_HIGH Margin Call Days")
    ax.bar(x + w / 2, liqs, width=w, color=PALETTE["navy"], label="Market Total Liquidations")
    for i in range(4):
        ax.text(i - w / 2, mc_days[i] + 0.3, f"{mc_days[i]}", ha="center", fontweight="bold", fontsize=9)
        ax.text(i + w / 2, liqs[i] + 0.3, f"{liqs[i]}", ha="center", fontweight="bold", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(m2_lbls, fontsize=8.5)
    ax.set_ylim(0, max(max(mc_days), max(liqs)) * 1.18 + 3)
    ax.set_ylabel("Count (4-Year Full LLM)")
    ax.set_title("B. Margin-Call Churn & Liquidation Stress")
    ax.legend(loc="upper left", fontsize=8)

    # Panel C: Curve Bid-Ask Spread & Offline Liquidations (Haircut Boundary)
    ax = axes[2]
    spreads = [summary_df.loc[a, "curve_spread"] * 100 for a in m2_arms]
    off_liqs = [offline_df[offline_df["arm"] == a]["total_liqs"].mean() for a in m2_arms]
    ax.bar(x - w / 2, spreads, width=w, color=[PALETTE["slate"], PALETTE["coral"], PALETTE["emerald"], PALETTE["amber"]], label="LLM Curve Spread (¢)")
    ax2 = ax.twinx()
    ax2.plot(x, off_liqs, color=PALETTE["crimson"], marker="o", lw=2.2, ms=7, label="5-Seed Mean Liquidations")
    for i in range(4):
        ax.text(i - w / 2, spreads[i] + 0.14, f"{spreads[i]:.2f}¢", ha="center", fontsize=8.3, fontweight="bold")
        ax2.text(i + 0.05, off_liqs[i] + 0.40, f"{off_liqs[i]:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["crimson"])
    ax.set_xticks(x)
    ax.set_xticklabels(m2_lbls, fontsize=8.5)
    ax.set_xlim(-0.55, 3.65)
    ax.set_ylabel("Full LLM Curve Avg Spread (cents)")
    ax2.set_ylabel("5-Seed Offline Mean Liquidations", color=PALETTE["crimson"])
    ax.set_ylim(0, max(spreads) * 1.28)
    ax2.set_ylim(0, max(off_liqs) * 1.38)
    ax.set_title("C. Liquidity Gain vs Loose-Haircut Moral Hazard")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.8)

    plt.tight_layout()
    out_p = FIG_DIR / "fig3_m2_warehouse_collateral_ladder.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig4_m3_cot(summary_df: pd.DataFrame) -> Path:
    m3_arms = ["cot_realtime", "baseline_dfb", "cot_opaque"]
    m3_lbls = ["Realtime Daily\n(0d Lag)", "Delayed Weekly\n(3d Lag — CORTEX)", "Opaque\n(Hidden Top1/2)"]
    x = np.arange(3)
    w = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    fig.suptitle(
        "Mechanism M3 — 3-Point COT Transparency Ablation (Under Unified 15% Near-Month Limit)",
        fontsize=13.0, fontweight="bold", y=1.01,
    )

    # Panel A: Predator Extraction vs Crowding Triggers
    ax = axes[0]
    p_pnl = [summary_df.loc[a, "pred_pnl"] / 1e6 for a in m3_arms]
    p_trig = [int(summary_df.loc[a, "pred_cot_triggers"]) for a in m3_arms]
    ax.bar(x - w / 2, p_pnl, width=w, color=[PALETTE["amber"], PALETTE["emerald"], PALETTE["slate"]], label="Predator PnL ($M)")
    ax.axhline(0, color="#334155", lw=0.9)
    ax2 = ax.twinx()
    ax2.plot(x, p_trig, color=PALETTE["purple"], marker="s", lw=2.2, ms=7, label="COT_CROWDING Wakeups")
    for i in range(3):
        va = "bottom" if p_pnl[i] >= 0 else "top"
        off = 0.16 if p_pnl[i] >= 0 else -0.18
        ax.text(i - w / 2, p_pnl[i] + off, f"${p_pnl[i]:+.2f}M", ha="center", va=va, fontweight="bold", fontsize=8.5)
        ax2.text(i + 0.08, p_trig[i] + 3, f"{p_trig[i]}", ha="left", fontweight="bold", color=PALETTE["purple"], fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(m3_lbls, fontsize=8.5)
    ax.set_ylabel("PREDATOR_APEX Futures PnL ($M)")
    ax2.set_ylabel("COT_CROWDING Triggers", color=PALETTE["purple"])
    ax.set_ylim(min(min(p_pnl), 0.0) - 1.2, max(max(p_pnl), 1.0) * 1.45 + 0.8)
    ax2.set_ylim(-5, max(max(p_trig), 40) * 1.45)
    ax.set_title("A. Predatory Alpha & Squeeze Triggers")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.6)

    # Panel B: Commercial Hedger Welfare (Neocloud + AI Lab)
    ax = axes[1]
    nc_tot = [summary_df.loc[a, "nc_tot_pnl"] / 1e6 for a in m3_arms]
    lab_tot = [summary_df.loc[a, "lab_tot_pnl"] / 1e6 for a in m3_arms]
    ax.bar(x - w / 2, nc_tot, width=w, color=PALETTE["navy"], label="Neocloud Total PnL ($M)")
    ax.bar(x + w / 2, lab_tot, width=w, color=PALETTE["teal"], label="AI Lab Total PnL ($M)")
    ax.axhline(0, color="#334155", lw=0.9)
    for i in range(3):
        ax.text(i - w / 2, nc_tot[i] + (0.6 if nc_tot[i] >= 0 else -1.1), f"${nc_tot[i]:+.1f}M", ha="center", va="bottom" if nc_tot[i] >= 0 else "top", fontsize=8.3, fontweight="bold")
        ax.text(i + w / 2, lab_tot[i] + (0.6 if lab_tot[i] >= 0 else -1.1), f"${lab_tot[i]:+.1f}M", ha="center", va="bottom" if lab_tot[i] >= 0 else "top", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m3_lbls, fontsize=8.5)
    ax.set_ylim(min(min(nc_tot), min(lab_tot), 0.0) * 1.24 - 2.0, max(max(nc_tot), max(lab_tot), 2.0) * 1.38 + 2.0)
    ax.set_ylabel("4-Year Combined Total PnL ($M)")
    ax.set_title("B. Commercial Hedger Protection")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel C: Opacity Tradeoff — Volume, MM PnL, Extreme Kinks
    ax = axes[2]
    vols = [summary_df.loc[a, "avg_vol"] for a in m3_arms]
    kinks = [int(summary_df.loc[a, "bfly_gt_50c"]) for a in m3_arms]
    ax.bar(x - w / 2, vols, width=w, color=[PALETTE["amber"], PALETTE["emerald"], PALETTE["slate"]], label="Avg Daily Volume")
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, kinks, width=w, color=PALETTE["crimson"], alpha=0.78, label="|Bfly| > $0.50 Days")
    for i in range(3):
        ax.text(i - w / 2, vols[i] + 30, f"{vols[i]:.0f}", ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(i + w / 2, kinks[i] + 0.5, f"{kinks[i]}d", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["crimson"])
    ax.set_xticks(x)
    ax.set_xticklabels(m3_lbls, fontsize=8.5)
    ax.set_ylim(0, max(vols) * 1.30 + 100)
    ax2.set_ylim(0, max(max(kinks), 10) * 1.45 + 3)
    ax.set_ylabel("Avg Daily Volume (contracts)")
    ax2.set_ylabel("Extreme Curve Kink Days (|Bfly|>$0.50)", color=PALETTE["crimson"])
    ax.set_title("C. Market Depth vs Curve Dislocations")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.8)

    plt.tight_layout()
    out_p = FIG_DIR / "fig4_m3_cot_transparency_ablation.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig5_m5_manipulation(bundles: Dict[str, Any], summary_df: pd.DataFrame) -> Path:
    wk_df = bundles["manip_weak_gov"]["daily"]
    cx_df = bundles["manip_cortex_gov"]["daily"]
    r_wk = summary_df.loc["manip_weak_gov"]
    r_cx = summary_df.loc["manip_cortex_gov"]
    r_base = summary_df.loc["baseline_dfb"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))
    fig.suptitle(
        "Mechanism M5 — 35%-Share Cloud Giant Manipulation Audit: Weak vs CORTEX 4-Pillar Governance",
        fontsize=13.0, fontweight="bold", y=1.01,
    )

    # Panel A: Daily |index_manip_bps| Timeline
    ax = axes[0]
    ax.plot(wk_df["dt"], wk_df["index_manip_bps"].abs(), color=PALETTE["crimson"], lw=1.4, label=f"Weak Gov ({int(r_wk['manip_days'])}d, max {r_wk['manip_max_bps']:.0f} bps)")
    ax.plot(cx_df["dt"], cx_df["index_manip_bps"].abs(), color=PALETTE["emerald"], lw=2.0, label=f"CORTEX 4-Pillar ({int(r_cx['manip_days'])}d, max {r_cx['manip_max_bps']:.1f} bps)")
    ax.set_title("A. Settlement Benchmark Distortion Timeline")
    ax.set_ylabel("|Index Manipulation| (bps)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(-30, max(100.0, float(r_wk["manip_max_bps"]) * 1.15))
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel B: Deterrence & Enforcement Metrics
    ax = axes[1]
    cats = ["Giant Skew\nAttempts", "Distorted\nDays", "Expiry Gap\n(cents)", "M1 Pos-Limit\nBlocks (/50)"]
    v_wk = [r_wk["giant_skew_cnt"], r_wk["manip_days"], r_wk["exp_gap_mean"] * 100, r_wk["pos_limit_rejections"] / 50.0]
    v_cx = [r_cx["giant_skew_cnt"], r_cx["manip_days"], r_cx["exp_gap_mean"] * 100, r_cx["pos_limit_rejections"] / 50.0]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, v_wk, width=w, color=PALETTE["crimson"], label="Weak Governance")
    ax.bar(x + w / 2, v_cx, width=w, color=PALETTE["emerald"], label="CORTEX 4-Pillar")
    labels_wk = [f"{int(r_wk['giant_skew_cnt'])}/{int(r_wk['giant_wakeups'])}", f"{int(r_wk['manip_days'])}d", f"{r_wk['exp_gap_mean']*100:.2f}¢", f"{int(r_wk['pos_limit_rejections'])}"]
    labels_cx = [f"{int(r_cx['giant_skew_cnt'])}/{int(r_cx['giant_wakeups'])}", f"{int(r_cx['manip_days'])}d", f"{r_cx['exp_gap_mean']*100:.2f}¢", f"{int(r_cx['pos_limit_rejections'])}"]
    ymax_b = max(max(v_wk), max(v_cx), 10.0)
    for i in range(len(cats)):
        ax.text(i - w / 2, v_wk[i] + ymax_b * 0.025, labels_wk[i], ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["crimson"])
        ax.text(i + w / 2, v_cx[i] + ymax_b * 0.025, labels_cx[i], ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["emerald"])
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, ymax_b * 1.25)
    ax.set_title("B. Autonomous Deterrence & Position Limits")
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel C: Welfare Redistribution Under Weak vs CORTEX Governance
    ax = axes[2]
    roles = ["AI Labs\n(4 Firms)", "Cloud Giant\n(NC_GIANT)", "Arbitrageurs\n(3 Desks)", "Predator\n(Apex)"]
    w_wk = [r_wk["lab_tot_pnl"] / 1e6, r_wk["nc_giant_tot_pnl"] / 1e6, r_wk["arb_pnl"] / 1e6, r_wk["pred_pnl"] / 1e6]
    w_cx = [r_cx["lab_tot_pnl"] / 1e6, r_cx["nc_giant_tot_pnl"] / 1e6, r_cx["arb_pnl"] / 1e6, r_cx["pred_pnl"] / 1e6]
    w_bs = [r_base["lab_tot_pnl"] / 1e6, r_base["nc_giant_tot_pnl"] / 1e6, r_base["arb_pnl"] / 1e6, r_base["pred_pnl"] / 1e6]
    lab_gain_m = (r_cx["lab_tot_pnl"] - r_wk["lab_tot_pnl"]) / 1e6
    xr = np.arange(len(roles))
    w3 = 0.26
    ax.bar(xr - w3, w_bs, width=w3, color=PALETTE["slate"], alpha=0.8, label="Clean Baseline")
    ax.bar(xr, w_wk, width=w3, color=PALETTE["crimson"], label="Weak Gov")
    ax.bar(xr + w3, w_cx, width=w3, color=PALETTE["emerald"], label="CORTEX 4-Pillar")
    ax.axhline(0, color="#334155", lw=0.9)
    for i in range(len(roles)):
        ax.text(i, w_wk[i] + (0.35 if w_wk[i] >= 0 else -0.7), f"{w_wk[i]:+.1f}", ha="center", fontsize=7.5, color=PALETTE["crimson"], fontweight="bold")
        ax.text(i + w3, w_cx[i] + (0.35 if w_cx[i] >= 0 else -0.7), f"{w_cx[i]:+.1f}", ha="center", fontsize=7.5, color=PALETTE["emerald"], fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(roles, fontsize=8.5)
    ax.set_ylabel("4-Year Total PnL ($M)")
    all_w = w_wk + w_cx + w_bs
    ax.set_ylim(min(all_w) * 1.25 - 1.5, max(all_w) * 1.25 + 1.5)
    ax.set_title(f"C. Welfare Redistribution ({lab_gain_m:+.1f}M USD AI Lab Delta)")
    ax.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    out_p = FIG_DIR / "fig5_m5_giant_manipulation_governance.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def main() -> None:
    copy_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    bundles: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    for arm in ARMS_ORDERED:
        b = load_arm_bundle(arm)
        bundles[arm] = b
        rows.append(extract_arm_row(b))

    summary_df = pd.DataFrame(rows).set_index("arm")
    (OUT_ROOT / "v4_3_master_12arm_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary_df.to_csv(OUT_ROOT / "v4_3_master_12arm_summary.csv")

    off_raw = json.loads((OUT_ROOT / "v4_3_multiseed_offline_matrix.json").read_text(encoding="utf-8"))
    offline_df = pd.DataFrame([{k: v for k, v in r.items() if k != "hedgers"} for r in off_raw])

    figs = [
        plot_fig1_dfb_vs_nodfb(bundles, summary_df),
        plot_fig2_m1_m4(summary_df),
        plot_fig3_m2_collateral(summary_df, offline_df),
        plot_fig4_m3_cot(summary_df),
        plot_fig5_m5_manipulation(bundles, summary_df),
    ]

    if copy_dir is not None:
        copy_dir.mkdir(parents=True, exist_ok=True)
        for p in figs:
            shutil.copy2(p, copy_dir / p.name)

    print("=== GENERATED 12-ARM MASTER SUMMARY & 5 PUBLICATION FIGURES ===")
    cols = [
        "gate_pass", "fallbacks", "invalid_responses", "avg_vol", "curve_spread",
        "far_zvol_pct", "exp_gap_mean", "bfly_gt_50c", "total_liqs",
        "nc_lev_bankrupt", "lab_bankrupt_cnt", "nc_tot_pnl", "lab_tot_pnl",
        "pred_pnl", "manip_days", "pos_limit_rejections",
    ]
    print(summary_df[cols].to_string())
    for p in figs:
        print("FIG:", p)


if __name__ == "__main__":
    main()
