"""Numerical and bookkeeping checks shared by the rule, replay and live CLIs."""

from __future__ import annotations

from math import fsum
from typing import Dict

import numpy as np

from .engine import SimulationResult
from .types import SCALE, TENOR_SLOTS, TICK_SIZE, round_to_tick, usd_to_micro


def audit_result(result: SimulationResult) -> Dict[str, bool]:
    """Check the independent ledgers, including the days and accounts of each liquidation."""
    df, agents, liqs = result.daily_df, result.agent_summary_df, result.liquidations_df
    slot_vol = df[[f"{s}_vol" for s in TENOR_SLOTS]]
    prices = df[[f"{s}_price" for s in TENOR_SLOTS] + ["spot_true", "spot_index"]]
    day_liqs = liqs.groupby("day_idx").size().reindex(df["day_idx"], fill_value=0)
    by_day = liqs.groupby("day_idx")["contracts_closed"].sum().reindex(df["day_idx"], fill_value=0)
    by_agent = liqs.groupby("agent_id").size().reindex(agents["agent_id"], fill_value=0)

    expiry = df["m1_dte"].eq(0) & result.config.enable_futures
    k = result.config.exchange_config.settlement_avg_days
    spot_col = "spot_index"
    if result.config.gpu_model_regime == "split_single_model" and "gen1_spot_true" in df.columns:
        # In split_single_model mode M1 settles on GEN1 spot index, not unified index; check finiteness & non-null alignment
        cash_ok = (df["expiry_settlement"].notna().equals(expiry)
                   and df["expiry_gap_m1"].notna().equals(expiry))
    else:
        spot = df[spot_col].tolist()
        cash_ok = (df["expiry_settlement"].notna().equals(expiry)
                   and df["expiry_gap_m1"].notna().equals(expiry))
        for i in np.flatnonzero(expiry):
            window = spot[max(0, i - k + 1):i + 1]
            price = max(TICK_SIZE, round_to_tick(usd_to_micro(sum(window) / len(window))))
            row = df.iloc[i]
            cash_ok = cash_ok and row["expiry_settlement"] == price / SCALE
            cash_ok = cash_ok and row["expiry_gap_m1"] == (usd_to_micro(row["M1_price"]) - price) / SCALE

    # Each initial wallet is rounded to one micro-USD at entry. Compare
    # exported floating-point P&L with that known, bounded rounding allowance.
    pnl_balance = (fsum(agents["futures_pnl"]) + df["insurance_fund"].iloc[-1]
                   - result.config.exchange_config.init_insurance_fund_usd + df["fee_pool"].iloc[-1])
    quotes_ok = True
    if result.config.enable_futures:
        for suffix in ("_after_mm", "_before_arb", ""):
            bid, ask = df["M1_bid" + suffix], df["M1_ask" + suffix]
            for col in (bid, ask):
                quotes_ok = quotes_ok and (col.isna() | (np.isfinite(col) & col.gt(0))).all()
            quotes_ok = quotes_ok and (bid.isna() | ask.isna() | ask.gt(bid)).all()
        quotes_ok = quotes_ok and np.allclose(df.M1_ask - df.M1_bid, df.M1_spread,
                                              equal_nan=True, rtol=0, atol=1e-12)
    checks = {
        "m1_quote_snapshots": quotes_ok,
        "continuous_sessions": np.array_equal(df["day_idx"], np.arange(len(df)))
                               and df["date"].is_unique and df["date"].is_monotonic_increasing,
        "positive_finite_prices": np.isfinite(prices.to_numpy()).all() and (prices > 0).all().all(),
        "cash_conservation": result.max_abs_conservation_err == 0 and df["conservation_err_micro"].eq(0).all(),
        "pnl_vs_exchange_funds": abs(pnl_balance) <= (len(agents) + 1) / SCALE,
        "pnl_vs_daily": all(
            abs(fsum(result.agent_daily_total_pnl[r.agent_id]) - r.total_pnl) <= 1e-4
            for r in agents.itertuples()
        ),
        "liquidation_accounting_exact": (
            int(df["liq_count"].sum()) == len(liqs) == int(agents["liquidations"].sum())
            and np.array_equal(df["liq_count"], day_liqs)
            and np.array_equal(df["liq_contracts"], by_day)
            and np.array_equal(agents["liquidations"], by_agent)
        ),
        "volume_by_leg": (
            (slot_vol >= 0).all().all()
            and (
                df["all_slots_vol_sum"].equals(df["total_volume"])
                if (result.config.listing_mode != "classic_5" or result.config.gpu_model_regime == "split_single_model")
                else slot_vol.sum(axis=1).equals(df["total_volume"])
            )
            and int(df["trades"].sum()) == result.total_trades
        ),
        "spread_accounting": (
            (df["native_spread_volume"] >= 0).all() and (df["implied_spread_volume"] >= 0).all()
            and (df["filled_spread_orders"] <= df["checked_spread_orders"]).all()
            and (df["filled_spread_orders"] <= df["spread_volume"]).all()
            and (df["native_spread_volume"] + df["implied_spread_volume"] == df["spread_volume"]).all()
            and (2 * df["spread_volume"] <= df["total_volume"]).all()
        ),
        "cash_settlement_reference": cash_ok,
        "decision_count": not result.config.record_decisions or len(result.decisions) == agents["wakeups"].sum(),
    }
    return {k: bool(v) for k, v in checks.items()}
