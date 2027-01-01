"""Empirical analytics: stylized facts, lead-lag price discovery, regime flips, MG effect, and welfare attribution."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from .engine import SimulationResult

PHASES = [
    ("P1: GenAI Boom (23Q1-24Q1)", "2023-01-02", "2024-03-31"),
    ("P2: Hopper Ramp (24Q2-24Q4)", "2024-04-01", "2024-12-31"),
    ("P3: Efficiency Shock (25Q1-25Q3)", "2025-01-01", "2025-09-30"),
    ("P4: Grid Crunch Squeeze (25Q4-26Q1)", "2025-10-01", "2026-03-31"),
    ("P5: B300 & API War (26Q2-26Q4)", "2026-04-01", "2026-12-31"),
]


def _m1_session_returns(df: pd.DataFrame) -> pd.Series:
    """Preserve the session index so lagged pairs do not jump over a roll."""
    same = df["M1_sym"] == df["M1_sym"].shift(1)
    return df["M1_price"].pct_change(fill_method=None).where(same)


def continuous_m1_returns(df: pd.DataFrame) -> pd.Series:
    """Sample of non-roll returns for distribution statistics and plots."""
    return _m1_session_returns(df).dropna()


def m1_liquidity_diagnostics(df: pd.DataFrame) -> Dict[str, int]:
    """Decompose incomplete M1 quotes by side and last-slice observation point.

    The three closing-gap groups partition days with a missing closing spread.
    They describe changes between snapshots, not the cause of a disappearance.
    """
    bid, ask = df.M1_bid.isna(), df.M1_ask.isna()
    close = bid | ask
    after_mm = df.M1_bid_after_mm.isna() | df.M1_ask_after_mm.isna()
    before_arb = df.M1_bid_before_arb.isna() | df.M1_ask_before_arb.isna()
    longest = current = 0
    for missing in close:
        current = current + 1 if missing else 0
        longest = max(longest, current)
    return {
        "missing_at_close": int(close.sum()),
        "missing_bid_only": int((bid & ~ask).sum()),
        "missing_ask_only": int((ask & ~bid).sum()),
        "missing_both": int((bid & ask).sum()),
        "missing_all_three_snapshots": int((close & before_arb & after_mm).sum()),
        "lost_before_arbitrage": int((close & before_arb & ~after_mm).sum()),
        "lost_after_pre_arbitrage_snapshot": int((close & ~before_arb).sum()),
        "two_sided_after_mm_but_incomplete_at_close": int((close & ~after_mm).sum()),
        "restored_by_close": int((~close & after_mm).sum()),
        "missing_at_expiry": int((close & df.m1_dte.eq(0)).sum()),
        "longest_run_sessions": longest,
    }


def compute_stylized_facts(res: SimulationResult) -> Dict[str, Any]:
    df = res.daily_df
    session_ret = _m1_session_returns(df)
    ret = session_ret.dropna()
    spot_ret = df["spot_index"].pct_change(fill_method=None).dropna()
    abs_ret = session_ret.abs()

    # Lead-lag cross-correlation: corr(dF_t, dS_{t+lag}). Positive lag > 0 means FUTURES LEADS SPOT!
    df_diff = df["M1_price"].diff()
    ds_diff = df["spot_index"].diff()
    valid_roll = df["M1_sym"] == df["M1_sym"].shift(1)
    df_diff = df_diff.where(valid_roll)
    lead_lag: Dict[int, float] = {}
    lead_lag_true: Dict[int, float] = {}
    dt_diff = df["spot_true"].diff()
    for lag in range(-5, 8):
        c = df_diff.corr(ds_diff.shift(-lag))
        lead_lag[lag] = float(c) if pd.notna(c) else 0.0
        ct = df_diff.corr(dt_diff.shift(-lag))
        lead_lag_true[lag] = float(ct) if pd.notna(ct) else 0.0
    best_lag = max(lead_lag, key=lambda k: lead_lag[k])

    # Term-structure regime counts (Contango vs Backwardation using Q2 - M1)
    slope = df["slope_q2_m1"]
    contango_days = int((slope > 0.02).sum())
    back_days = int((slope < -0.02).sum())
    flat_days = int(len(df) - contango_days - back_days)
    sign_series = np.where(slope > 0.02, 1, np.where(slope < -0.02, -1, 0))
    nz = sign_series[sign_series != 0]
    flips = int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0

    # Roll-window vs non-roll-window microstructure
    rw = df[df["is_roll_window"] == 1]
    nrw = df[df["is_roll_window"] == 0]

    # Keep the original comparison against the same-day spot index. The
    # cash delivery reference is a separate, tick-rounded trailing average.
    exp_days = df[df["m1_dte"] == 0]
    gaps = exp_days.get("expiry_gap_m1", pd.Series(dtype=float)).dropna().abs()
    mean_exp_abs_basis = float(exp_days["basis_m1"].abs().mean()) if len(exp_days) > 0 else 0.0
    mean_abs_basis = float(df["basis_m1"].abs().mean())
    max_abs_basis = float(df["basis_m1"].abs().max())

    return {
        "label": res.label,
        "num_days": len(df),
        "total_trades": res.total_trades,
        "avg_daily_volume": float(df["total_volume"].mean()),
        "avg_open_interest": float(df["total_oi"].mean()),
        "max_open_interest": int(df["total_oi"].max()),
        "m1_ann_vol": float(ret.std() * np.sqrt(252.0)),
        "spot_ann_vol": float(spot_ret.std() * np.sqrt(252.0)),
        "m1_skewness": float(stats.skew(ret)),
        "m1_excess_kurtosis": float(stats.kurtosis(ret)),
        "ret_autocorr_1": float(session_ret.autocorr(1)),
        "abs_ret_autocorr_1": float(abs_ret.autocorr(1)),
        "abs_ret_autocorr_5": float(abs_ret.autocorr(5)),
        "lead_lag_corr": lead_lag,
        "lead_lag_true_corr": lead_lag_true,
        "best_lead_lag_days": int(best_lag),
        "contango_days": contango_days,
        "backwardation_days": back_days,
        "flat_days": flat_days,
        "regime_flips": flips,
        "mean_abs_basis_usd": mean_abs_basis,
        "mean_expiry_abs_basis_usd": mean_exp_abs_basis,
        "cash_settlements": int(len(gaps)),
        "mean_expiry_abs_settlement_gap_usd": float(gaps.mean()) if len(gaps) else None,
        "max_expiry_abs_settlement_gap_usd": float(gaps.max()) if len(gaps) else None,
        "max_abs_basis_usd": max_abs_basis,
        "roll_window_avg_spread": float(rw["M1_spread"].mean()),
        "non_roll_avg_spread": float(nrw["M1_spread"].mean()),
        "roll_window_avg_vol": float(rw["M1_vol"].mean()),
        "non_roll_avg_vol": float(nrw["M1_vol"].mean()),
        "roll_window_liqs_per_day": float(rw["liq_count"].mean()),
        "non_roll_liqs_per_day": float(nrw["liq_count"].mean()),
        "total_liquidations": int(df["liq_count"].sum()),
        "total_liq_contracts": int(df["liq_contracts"].sum()),
        "final_insurance_fund": float(df["insurance_fund"].iloc[-1]),
        "final_fee_pool": float(df["fee_pool"].iloc[-1]),
        "max_abs_conservation_err": res.max_abs_conservation_err,
        "info_delays": res.info_delays,
    }


def _block_sum_std(arr: np.ndarray, block: int) -> float:
    n = (len(arr) // block) * block
    if n < block * 2:
        return float(arr.std())
    blocks = arr[:n].reshape(-1, block).sum(axis=1)
    return float(blocks.std(ddof=1))


def compare_counterfactual(world_a: SimulationResult, world_b: SimulationResult) -> pd.DataFrame:
    """Compare World A (no futures) vs World B (with CX-SIM futures) for industrial hedgers.

    Reports BOTH:
    - Quarterly (63-day) & Monthly (21-day) realized cash-flow variance reduction (matches the ~3-mo hedge horizon!)
    - Daily MTM PnL variance change (exposes the Metallgesellschaft horizon-mismatch liquidity effect!)
    """
    sa = world_a.agent_summary_df.set_index("agent_id")
    sb = world_b.agent_summary_df.set_index("agent_id")
    rows: List[Dict[str, Any]] = []
    for aid in sb.index:
        role = sb.loc[aid, "role"]
        if role not in ("NEOCLOUD", "AI_LAB"):
            continue
        da = np.asarray(world_a.agent_daily_total_pnl[aid], dtype=float)
        db = np.asarray(world_b.agent_daily_total_pnl[aid], dtype=float)
        std_a = float(da.std())
        std_b = float(db.std())
        m_std_a = _block_sum_std(da, 21)
        m_std_b = _block_sum_std(db, 21)
        q_std_a = _block_sum_std(da, 63)
        q_std_b = _block_sum_std(db, 63)
        h_std_a = _block_sum_std(da, 126)
        h_std_b = _block_sum_std(db, 126)
        # Also IFRS-9 economic hedge effectiveness: compare variance across horizons
        # (1d = MTM liquidity mismatch, 21d = monthly, 63d = quarterly, 126d = semi-annual)
        q_var_red = 1.0 - (q_std_b ** 2) / max(1e-6, q_std_a ** 2)
        h_var_red = 1.0 - (h_std_b ** 2) / max(1e-6, h_std_a ** 2)
        m_var_red = 1.0 - (m_std_b ** 2) / max(1e-6, m_std_a ** 2)
        d_var_red = 1.0 - (std_b ** 2) / max(1e-6, std_a ** 2)
        rows.append({
            "agent_id": aid,
            "name": sb.loc[aid, "name"],
            "role": role,
            "pnl_world_a": float(sa.loc[aid, "total_pnl"]),
            "pnl_world_b": float(sb.loc[aid, "total_pnl"]),
            "futures_pnl_b": float(sb.loc[aid, "futures_pnl"]),
            "pnl_delta": float(sb.loc[aid, "total_pnl"] - sa.loc[aid, "total_pnl"]),
            "daily_std_a": std_a,
            "daily_std_b": std_b,
            "monthly_std_a": m_std_a,
            "monthly_std_b": m_std_b,
            "quarterly_std_a": q_std_a,
            "quarterly_std_b": q_std_b,
            "semiannual_std_a": h_std_a,
            "semiannual_std_b": h_std_b,
            "variance_reduction_pct": q_var_red * 100.0,   # headline: quarterly (63d) hedge effectiveness
            "semiannual_var_red_pct": h_var_red * 100.0,
            "monthly_var_red_pct": m_var_red * 100.0,
            "daily_var_red_pct": d_var_red * 100.0,
            "sharpe_a": float(sa.loc[aid, "sharpe_total"]),
            "sharpe_b": float(sb.loc[aid, "sharpe_total"]),
            "margin_call_days_b": int(sb.loc[aid, "margin_call_days"]),
            "liquidations_b": int(sb.loc[aid, "liquidations"]),
            "distressed_a": bool(sa.loc[aid, "distressed"]),
            "distressed_b": bool(sb.loc[aid, "distressed"]),
            "bankrupt_b": bool(sb.loc[aid, "bankrupt"]),
        })
    return pd.DataFrame(rows)


def role_welfare_table(res: SimulationResult) -> pd.DataFrame:
    df = res.agent_summary_df
    grp = df.groupby("role", as_index=False).agg(
        count=("agent_id", "count"),
        init_futures_cash=("init_futures_cash", "sum"),
        futures_pnl=("futures_pnl", "sum"),
        physical_pnl=("physical_pnl", "sum"),
        total_pnl=("total_pnl", "sum"),
        fees_paid=("fees_paid", "sum"),
        liquidations=("liquidations", "sum"),
        bankruptcies=("bankrupt", "sum"),
        margin_call_days=("margin_call_days", "sum"),
    )
    grp["futures_roi_pct"] = 100.0 * grp["futures_pnl"] / np.maximum(1.0, grp["init_futures_cash"])
    return grp.sort_values("futures_pnl", ascending=False)


def phase_summary_table(res: SimulationResult) -> pd.DataFrame:
    df = res.daily_df
    rows = []
    for name, a, b in PHASES:
        sub = df[(df["date"] >= a) & (df["date"] <= b)]
        if sub.empty:
            continue
        rows.append({
            "phase": name,
            "days": len(sub),
            "spot_start": float(sub["spot_true"].iloc[0]),
            "spot_min": float(sub["spot_true"].min()),
            "spot_max": float(sub["spot_true"].max()),
            "spot_end": float(sub["spot_true"].iloc[-1]),
            "m1_mean": float(sub["M1_price"].mean()),
            "avg_slope_q2_m1": float(sub["slope_q2_m1"].mean()),
            "contango_pct": 100.0 * float((sub["slope_q2_m1"] > 0.02).mean()),
            "avg_util_pct": 100.0 * float(sub["utilization"].mean()),
            "avg_crunch_spread": float(sub["crunch_spread"].mean()),
            "avg_vol": float(sub["total_volume"].mean()),
            "avg_m1_spread_usd": float(sub["M1_spread"].mean()),
            "liquidations": int(sub["liq_count"].sum()),
        })
    return pd.DataFrame(rows)


def check_rumor_reactions(res: SimulationResult) -> pd.DataFrame:
    """Measure short-term M1 price dislocation & subsequent 5-day reversion around false rumors."""
    df = res.daily_df.set_index("day_idx")
    rows = []
    for ev in res.events:
        if not ev.is_rumor:
            continue
        d = ev.public_day
        if d - 1 not in df.index or d + 5 not in df.index:
            continue
        p0 = float(df.loc[d - 1, "M1_price"])
        p1 = float(df.loc[d + 1, "M1_price"]) if d + 1 in df.index else float(df.loc[d, "M1_price"])
        p5 = float(df.loc[d + 5, "M1_price"])
        s0 = float(df.loc[d - 1, "spot_true"])
        s5 = float(df.loc[d + 5, "spot_true"])
        rows.append({
            "event_id": ev.event_id,
            "date": ev.public_date,
            "headline": ev.headline[:58],
            "m1_move_1d_pct": 100.0 * (p1 / p0 - 1.0),
            "m1_move_5d_pct": 100.0 * (p5 / p0 - 1.0),
            "spot_move_5d_pct": 100.0 * (s5 / s0 - 1.0),
        })
    return pd.DataFrame(rows)


def roll_adjusted_futures_price_series(
    df: pd.DataFrame,
    price_col: str = "M1_price",
    sym_col: str = "M1_sym",
    next_price_col: str = "M2_price",
    next_sym_col: str = "M2_sym",
) -> pd.Series:
    """Construct a roll-free cumulative futures price-level series by stitching exact same-contract daily changes.

    Avoids spurious roll-day basis jumps when evaluating multi-week IFRS-9 hedge effectiveness R^2.
    """
    prices = df[price_col].to_numpy(dtype=float)
    syms = df[sym_col].astype(str).to_numpy() if sym_col in df.columns else None
    has_next = (next_price_col in df.columns) and (next_sym_col in df.columns)
    next_prices = df[next_price_col].to_numpy(dtype=float) if has_next else None
    next_syms = df[next_sym_col].astype(str).to_numpy() if has_next else None

    deltas = np.zeros(len(prices), dtype=float)
    for i in range(1, len(prices)):
        if syms is None or syms[i] == syms[i - 1]:
            deltas[i] = prices[i] - prices[i - 1]
        elif has_next and next_syms is not None and next_prices is not None and syms[i] == next_syms[i - 1]:
            deltas[i] = prices[i] - next_prices[i - 1]
        else:
            deltas[i] = 0.0
    base = float(prices[0]) if len(prices) > 0 else 0.0
    return pd.Series(base + np.cumsum(deltas), index=df.index, name=f"{price_col}_roll_adj")


def compute_ifrs9_hedge_effectiveness(
    df: pd.DataFrame,
    horizon_days: int = 21,
    spot_col: str = "spot_true",
) -> Dict[str, float]:
    """Compute roll-adjusted IFRS-9 hedge effectiveness regression (dS_h vs roll-free dF_h) over `horizon_days`.

    In split_single_model arms (where `G2_M1_price` & `gen2_share` exist), also computes the dynamic
    two-contract (G1 + G2 weighted by active market share) composite hedge effectiveness R^2.
    """
    h = max(1, int(horizon_days))
    if len(df) <= h + 5:
        return {"horizon_days": float(h), "r2": 0.0, "beta": 0.0, "corr": 0.0}

    f1_cont = roll_adjusted_futures_price_series(df, "M1_price", "M1_sym", "M2_price", "M2_sym")
    ds = df[spot_col].diff(h)

    if "G2_M1_price" in df.columns and "gen2_share" in df.columns and "gen1_spot_true" in df.columns:
        # In split-model arms, M1_price tracks G1_M1 while G2_M1 tracks GEN2; evaluate dynamic fleet-weighted hedge
        df1_1d = f1_cont.diff(1).fillna(0.0)
        # Exclude roll jumps on G2_M1 (roll days align with M1_sym changes)
        same_m1 = (df["M1_sym"] == df["M1_sym"].shift(1)).fillna(True)
        dg2_1d = df["G2_M1_price"].diff(1).where(same_m1, 0.0).fillna(0.0)
        w_g2 = df["gen2_share"].clip(0.0, 1.0).shift(1).fillna(df["gen2_share"].iloc[0])
        comp_1d = (1.0 - w_g2) * df1_1d + w_g2 * dg2_1d
        f_used = float(df["spot_true"].iloc[0]) + comp_1d.cumsum()
        df_h = f_used.diff(h)
        # True physical composite exposure
        s_comp_1d = (1.0 - w_g2) * df["gen1_spot_true"].diff(1).fillna(0.0) + w_g2 * df["gen2_spot_norm_true"].diff(1).fillna(0.0)
        ds = (float(df["spot_true"].iloc[0]) + s_comp_1d.cumsum()).diff(h)
    else:
        df_h = f1_cont.diff(h)

    valid = pd.concat([ds.rename("ds"), df_h.rename("df")], axis=1).dropna()
    if len(valid) < 10 or float(valid["df"].std()) < 1e-9 or float(valid["ds"].std()) < 1e-9:
        return {"horizon_days": float(h), "r2": 0.0, "beta": 0.0, "corr": 0.0}
    slope, _, r_val, _, _ = stats.linregress(valid["df"].to_numpy(), valid["ds"].to_numpy())
    return {
        "horizon_days": float(h),
        "r2": round(float(r_val ** 2), 4),
        "beta": round(float(slope), 4),
        "corr": round(float(r_val), 4),
    }
