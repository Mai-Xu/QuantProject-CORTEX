"""Publication-quality matplotlib visualizations for CORTEX Track 2."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analytics import PHASES, continuous_m1_returns
from .engine import SimulationResult

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "legend.framealpha": 0.9,
})


def _shade_phases(ax) -> None:
    colors = ["#fee2e2", "#e0f2fe", "#dcfce7", "#fef3c7", "#ede9fe"]
    for (_, a, b), c in zip(PHASES, colors):
        ax.axvspan(pd.to_datetime(a), pd.to_datetime(b), color=c, alpha=0.22, zorder=0)


def generate_all_figures(
    out_dir: Path,
    world_a: SimulationResult,
    world_b: SimulationResult,
    world_sym: SimulationResult,
    world_fb: SimulationResult,
    world_hike: SimulationResult,
    world_copper: SimulationResult,
    cf_df: pd.DataFrame,
    role_df: pd.DataFrame,
    facts_b: Dict,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    df = world_b.daily_df.copy()
    dates = pd.to_datetime(df["date"])

    # 1. Spot & 5-Contract Forward Curve Evolution + Term Structure Slope + Volume/OI
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1, 1.0]})
    _shade_phases(axes[0])
    axes[0].plot(dates, df["spot_index"], color="#111827", lw=2.0, label="Spot Index (S_index)", zorder=5)
    axes[0].plot(dates, df["M1_price"], color="#2563eb", lw=1.2, alpha=0.9, label="M1 (Front)")
    axes[0].plot(dates, df["Q1_price"], color="#059669", lw=1.1, alpha=0.85, label="Q1 (Next Qtr)")
    axes[0].plot(dates, df["Q2_price"], color="#d97706", lw=1.1, alpha=0.85, label="Q2 (2nd Qtr)")
    axes[0].plot(dates, df["Q3_price"], color="#7c3aed", lw=1.0, alpha=0.8, ls="--", label="Q3 (3rd Qtr)")
    # Annotate key historical shocks
    for iso, lbl, dy in [
        ("2023-03-14", "GPT-4", 0.35),
        ("2024-04-11", "Hopper Ramp", 0.35),
        ("2024-08-03", "B200 Delay", 0.35),
        ("2025-01-27", "DeepSeek-R1", 0.45),
        ("2025-10-30", "Grid Freeze", -0.55),
        ("2026-04-02", "B300 Ramp", 0.35),
    ]:
        sub = df[df["date"] >= iso]
        if not sub.empty:
            r0 = sub.iloc[0]
            axes[0].annotate(
                lbl, xy=(pd.to_datetime(r0["date"]), r0["spot_index"]),
                xytext=(0, 18 if dy > 0 else -24), textcoords="offset points",
                fontsize=8, ha="center", arrowprops=dict(arrowstyle="->", color="#4b5563", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9ca3af", alpha=0.85),
            )
    axes[0].set_ylabel("USD / H100-eq GPU-hr")
    axes[0].set_title("CORTEX CX-SIM: 2023-2026 Spot Index & 5-Contract Rolling Futures Curve (World B)")
    axes[0].legend(ncol=6, loc="upper right", fontsize=8.5)

    slope = df["slope_q2_m1"]
    axes[1].axhline(0, color="#374151", lw=0.9)
    axes[1].fill_between(dates, slope, 0, where=(slope >= 0), color="#16a34a", alpha=0.45, label="Contango (Q2 > M1)")
    axes[1].fill_between(dates, slope, 0, where=(slope < 0), color="#dc2626", alpha=0.45, label="Backwardation (Q2 < M1)")
    axes[1].plot(dates, slope, color="#1f2937", lw=0.8)
    axes[1].set_ylabel("Q2 - M1 ($/hr)")
    axes[1].set_title(f"Term Structure Slope & Regime Flips (Total Flips = {facts_b['regime_flips']})")
    axes[1].legend(loc="upper right", fontsize=8.5)

    ax_oi = axes[2].twinx()
    ax_oi.spines["top"].set_visible(False)
    axes[2].bar(dates, df["total_volume"], width=2.0, color="#60a5fa", alpha=0.55, label="Daily Volume")
    ax_oi.plot(dates, df["total_oi"], color="#1e3a8a", lw=1.4, label="Total Open Interest")
    axes[2].set_ylabel("Volume (contracts)")
    ax_oi.set_ylabel("Open Interest (contracts)", color="#1e3a8a")
    axes[2].set_title("Aggregate Trading Volume & Open Interest across All 5 Tenors")
    axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    p = out_dir / "fig1_market_evolution.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(p)

    # 2. Term-Structure Snapshots at 6 Iconic Dates (5-Contract Curves!)
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    snap_dates = [
        ("2023-06-15", "2023-06 (Peak Shortage)", "#dc2626"),
        ("2024-06-25", "2024-06 (Hopper Ramp)", "#ea580c"),
        ("2024-08-09", "2024-08 (B200 Delay)", "#d97706"),
        ("2025-02-05", "2025-02 (Post-DeepSeek)", "#059669"),
        ("2026-01-12", "2026-01 (Grid Squeeze)", "#2563eb"),
        ("2026-05-15", "2026-05 (B300 Ramp)", "#7c3aed"),
    ]
    x_pos = np.arange(5)
    for iso, lbl, col in snap_dates:
        sub = df[df["date"] >= iso]
        if sub.empty:
            continue
        r = sub.iloc[0]
        ys = [r[f"{s}_price"] for s in ("M1", "M2", "Q1", "Q2", "Q3")]
        ax.plot(x_pos, ys, marker="o", lw=2.0, color=col, label=f"{lbl} (Spot ${r['spot_index']:.2f})")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["M1\n(Front)", "M2\n(Next Mo)", "Q1\n(Next Qtr)", "Q2\n(2nd Qtr)", "Q3\n(3rd Qtr)"])
    ax.set_ylabel("Futures Mark Price (USD / GPU-hr)")
    ax.set_ylim(1.5, 6.95)
    ax.set_title("5-Contract Forward Curve Snapshots Across Market Regimes (Contango vs Backwardation)")
    ax.legend(fontsize=9, ncol=2, loc="upper center")
    fig.tight_layout()
    p = out_dir / "fig2_term_structure_snapshots.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(p)

    # 3. Physical Economy & Macro Drivers
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    axes[0, 0].plot(dates, df["k_active"], label="Active GPU Capacity (K_active)", lw=1.8, color="#2563eb")
    axes[0, 0].plot(dates, df["grid_cap_gpu"], label="Energized Grid Ceiling (GW-eq)", lw=1.8, color="#dc2626", ls="--")
    axes[0, 0].plot(dates, df["total_demand"], label="Effective Total Demand", lw=1.8, color="#059669")
    axes[0, 0].set_title("Physical Supply vs Grid Ceiling vs Demand (1k-GPU eq)")
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].plot(dates, df["utilization"] * 100.0, color="#b45309", lw=1.6, label="Utilization (%)")
    axes[0, 1].axhline(90, color="#dc2626", ls=":", lw=1.0, label="Scarcity Elbow (90%)")
    axes[0, 1].set_title("Compute Utilization Rate (Hockey-Stick Driver)")
    axes[0, 1].set_ylabel("%")
    axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].plot(dates, df["fed_rate"] * 100.0, color="#1d4ed8", lw=1.8, label="Fed Funds Rate (%)")
    ax_c = axes[1, 0].twinx()
    ax_c.spines["top"].set_visible(False)
    ax_c.plot(dates, df["copper_idx"], color="#b45309", lw=1.5, ls="--", label="Copper/Infra Index")
    axes[1, 0].set_title("Macro Drivers: Fed Funds Rate & Copper/Transformer Index")
    axes[1, 0].set_ylabel("Fed Rate (%)", color="#1d4ed8")
    ax_c.set_ylabel("Copper Index (1.0=2023)", color="#b45309")

    axes[1, 1].plot(dates, df["api_price_idx"], color="#059669", lw=1.6, label="API Revenue / GPU-hr")
    axes[1, 1].plot(dates, df["spot_true"], color="#111827", lw=1.5, label="Spot GPU Rental")
    axes[1, 1].fill_between(dates, df["api_price_idx"], df["spot_true"],
                            where=(df["api_price_idx"] >= df["spot_true"]), color="#16a34a", alpha=0.25, label="Positive Crunch Spread")
    axes[1, 1].fill_between(dates, df["api_price_idx"], df["spot_true"],
                            where=(df["api_price_idx"] < df["spot_true"]), color="#dc2626", alpha=0.35, label="Negative Crunch Spread")
    axes[1, 1].set_title("AI Lab Crunch Spread (API Revenue - Spot Rental)")
    axes[1, 1].set_ylabel("USD / GPU-hr")
    axes[1, 1].legend(fontsize=8)
    for ax in axes[1]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    p = out_dir / "fig3_macro_physical_drivers.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(p)

    # 4. Counterfactual Welfare & Variance Reduction (World A vs World B) + Role PnL Attribution
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    y = np.arange(len(cf_df))
    colors = ["#2563eb" if r == "NEOCLOUD" else "#059669" for r in cf_df["role"]]
    axes[0].barh(y, cf_df["variance_reduction_pct"], color=colors, alpha=0.85)
    axes[0].axvline(0, color="#111827", lw=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{n}\n({r})" for n, r in zip(cf_df["name"], cf_df["role"])], fontsize=8.5)
    axes[0].set_xlabel("Quarterly (63d) Earnings Variance Reduction (%) — World B vs World A")
    axes[0].set_title("Hedge Effectiveness for Industrial Participants (Matched 3-Mo Horizon)")

    ry = np.arange(len(role_df))
    rcols = ["#16a34a" if v >= 0 else "#dc2626" for v in role_df["futures_pnl"]]
    axes[1].barh(ry, role_df["futures_pnl"] / 1e6, color=rcols, alpha=0.85)
    axes[1].axvline(0, color="#111827", lw=0.9)
    axes[1].set_yticks(ry)
    axes[1].set_yticklabels(role_df["role"], fontsize=9)
    axes[1].set_xlabel("Cumulative Futures PnL ($ Millions, Zero-Sum Net of Fees)")
    axes[1].set_title("Futures Wealth Redistribution by Market Role (2023-2026)")
    fig.tight_layout()
    p = out_dir / "fig4_welfare_and_hedging.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(p)

    # 5. Metallgesellschaft Liquidity Case Study (NC_LEV_HIGH during 2025 Q3 - 2026 Q2)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    sub_b = world_b.daily_df[(world_b.daily_df["date"] >= "2025-07-01") & (world_b.daily_df["date"] <= "2026-12-31")]
    sub_h = world_hike.daily_df[(world_hike.daily_df["date"] >= "2025-07-01") & (world_hike.daily_df["date"] <= "2026-12-31")]
    sd = pd.to_datetime(sub_b["date"])
    axes[0].plot(sd, sub_b["M1_price"], label="M1 Futures (Baseline)", lw=1.8, color="#2563eb")
    axes[0].plot(sd, sub_b["spot_index"], label="Spot Index", lw=1.5, color="#111827", ls="--")
    axes[0].set_ylabel("USD / GPU-hr")
    axes[0].set_title("Metallgesellschaft Case Study: Leveraged Neocloud (HyperScale-X) in 2025-2026 Grid Squeeze")
    axes[0].legend()

    axes[1].plot(sd, (sub_b["nc_lev_cash"] + sub_b["nc_lev_credit_avail"]) / 1e6, label="Off-Exchange Liquid Buffer (Baseline)", lw=1.8, color="#059669")
    axes[1].plot(sd, (sub_h["nc_lev_cash"] + sub_h["nc_lev_credit_avail"]) / 1e6, label="Liquid Buffer (+200bp Stress Hike)", lw=1.8, color="#dc2626", ls="--")
    axes[1].axhline(0, color="#111827", lw=0.8)
    axes[1].set_ylabel("$ Millions")
    axes[1].set_title("HyperScale-X Available Operating Cash + Undrawn Credit Line")
    axes[1].legend()

    axes[2].plot(sd, sub_b["nc_lev_pos"], label="Net Futures Position (Baseline)", lw=1.6, color="#7c3aed")
    axes[2].plot(sd, sub_h["nc_lev_pos"], label="Net Futures Position (+200bp Hike)", lw=1.6, color="#ea580c", ls=":")
    axes[2].bar(sd, sub_b["liq_count"] * -80, width=2.0, color="#dc2626", alpha=0.4, label="Market-Wide Liq Events (scaled)")
    axes[2].set_ylabel("Contracts")
    axes[2].set_title("Short Hedge Position & Forced Liquidation Activity")
    axes[2].legend(fontsize=8.5)
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    p = out_dir / "fig5_metallgesellschaft_squeeze.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(p)

    # 6. Microstructure: Lead-Lag, Basis Convergence, Return Fat Tails, & Scenario Comparison
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    ll_map = {int(k): float(v) for k, v in facts_b["lead_lag_corr"].items()}
    lags = sorted(ll_map.keys())
    vals = [ll_map[k] for k in lags]
    bcols = ["#2563eb" if k > 0 else ("#111827" if k == 0 else "#9ca3af") for k in lags]
    axes[0, 0].bar(lags, vals, color=bcols, alpha=0.85)
    axes[0, 0].axvline(0, color="#374151", lw=0.8)
    axes[0, 0].set_xlabel("Lag k (days): k > 0 means Futures LEADS Spot")
    axes[0, 0].set_ylabel("Corr(dM1_t, dS_{t+k})")
    axes[0, 0].set_title("Price Discovery Lead-Lag Cross-Correlation")

    axes[0, 1].plot(dates, df["basis_m1"], color="#4f46e5", lw=0.9, label="M1 - Spot Index")
    axes[0, 1].axhline(0, color="#111827", lw=0.8)
    exp_sub = df[df["m1_dte"] == 0]
    axes[0, 1].scatter(pd.to_datetime(exp_sub["date"]), exp_sub["basis_m1"], color="#dc2626", s=16, zorder=5, label="Expiry Day Basis")
    axes[0, 1].set_title("Front-Month Basis & Expiry Convergence")
    axes[0, 1].set_ylabel("USD / GPU-hr")
    axes[0, 1].legend(fontsize=8.5)
    axes[0, 1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ret = continuous_m1_returns(df)
    axes[1, 0].hist(ret * 100.0, bins=55, density=True, color="#3b82f6", alpha=0.65, label="Simulated M1 Returns")
    xs = np.linspace(ret.min() * 100, ret.max() * 100, 200)
    mu, sd_r = ret.mean() * 100, ret.std() * 100
    axes[1, 0].plot(xs, (1 / (sd_r * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - mu) / sd_r) ** 2),
                    color="#dc2626", lw=1.8, ls="--", label="Gaussian Fit")
    axes[1, 0].set_xlabel("Daily Return (%)")
    axes[1, 0].set_title(f"Return Distribution (Skew={facts_b['m1_skewness']:.2f}, ExKurt={facts_b['m1_excess_kurtosis']:.2f})")
    axes[1, 0].legend(fontsize=8.5)

    axes[1, 1].plot(dates, world_b.daily_df["spot_index"], label="Baseline (World B)", lw=1.7, color="#111827")
    axes[1, 1].plot(dates, world_copper.daily_df["spot_index"], label="Stress: Copper/Xformer Boom", lw=1.5, color="#059669", ls="--")
    axes[1, 1].plot(dates, world_fb.daily_df["spot_index"], label="Endogenous CapEx Feedback (D_FB)", lw=1.4, color="#d97706", ls=":")
    axes[1, 1].set_title("Counterfactual Spot Paths: Macro Shock & CapEx Feedback", fontsize=11)
    axes[1, 1].set_ylabel("USD / GPU-hr")
    axes[1, 1].legend(fontsize=8.5)
    axes[1, 1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    p = out_dir / "fig6_microstructure_and_scenarios.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(p)

    # 7. Information Asymmetry Delay Profile + Symmetric vs Asymmetric Basis/Spread
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    delays = world_b.info_delays
    roles_sorted = sorted(delays.keys(), key=lambda r: delays[r])
    dvals = [delays[r] for r in roles_sorted]
    dcols = ["#059669" if v < 0 else ("#2563eb" if v <= 1 else "#dc2626") for v in dvals]
    axes[0].barh(roles_sorted, dvals, color=dcols, alpha=0.85)
    axes[0].axvline(0, color="#111827", lw=0.9)
    axes[0].set_xlabel("Avg Arrival Delay vs Public Wire (Trading Days; <0 = Early Signal)")
    axes[0].set_title("Asymmetric Information Arrival Latency by Role")

    axes[1].plot(dates, world_b.daily_df["M1_spread"].rolling(20, min_periods=3).mean(), label="Asymmetric + Rumors (World B)", lw=1.6, color="#dc2626")
    axes[1].plot(dates, world_sym.daily_df["M1_spread"].rolling(20, min_periods=3).mean(), label="Symmetric Info (World C_SYM)", lw=1.6, color="#2563eb", ls="--")
    axes[1].set_ylabel("20d Rolling Avg M1 Spread ($/hr)")
    axes[1].set_title("Adverse Selection Impact on Bid-Ask Spread")
    axes[1].legend(fontsize=9)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p = out_dir / "fig7_info_asymmetry.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(p)

    return saved
