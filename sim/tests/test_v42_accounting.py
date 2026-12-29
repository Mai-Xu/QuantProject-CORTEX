"""Short reproducible checks for daily reports, calendar boundaries and ablations."""

import datetime as dt
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from cortex_sim.analytics import compute_stylized_facts, continuous_m1_returns, m1_liquidity_diagnostics
from cortex_sim.calendar import TradingCalendar
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.exchange import ExchangeConfig
from cortex_sim.validation import audit_result


class TestConfiguration(unittest.TestCase):
    def test_unknown_scenario_and_empty_experiment_are_errors(self):
        for cfg in (SimulationConfig(scenario="basleine"), SimulationConfig(max_days=0),
                    SimulationConfig(slices_per_day=0), SimulationConfig(cot_lag_days=-1),
                    SimulationConfig(exchange_config=ExchangeConfig(settlement_avg_days=0))):
            with self.assertRaises(ValueError):
                SimulationEngine(cfg)

    def test_disable_spreads_propagates_even_with_an_explicit_exchange(self):
        shared = ExchangeConfig(enable_native_spreads=True, fast_ema=True)
        cfg = SimulationConfig.v4_preset(exchange_config=shared, enable_native_spreads=False,
                                         enable_microstructure_v4=False, max_days=3, slices_per_day=1)
        engine = SimulationEngine(cfg)
        result = engine.run()
        self.assertEqual(engine.exchange.spread_books, {})
        self.assertFalse(engine.exchange.config.fast_ema)
        self.assertTrue(shared.enable_native_spreads and shared.fast_ema)
        self.assertEqual(result.daily_df["spread_volume"].sum(), 0)
        self.assertTrue(all(audit_result(result).values()))
        self.assertTrue(result.liquidations_df.empty)
        self.assertIn("contracts_closed", result.liquidations_df)

    def test_calendar_start_after_expiry_and_out_of_range_lookup(self):
        cal = TradingCalendar(dt.date(2026, 1, 26), dt.date(2026, 2, 13))
        self.assertEqual(cal.active_symbols(0)[0], "CX2602")
        self.assertEqual(cal.date_str(cal.date_to_sim_idx("2026-01-31")), "2026-02-02")
        self.assertGreaterEqual(cal.date_to_sim_idx("2050-01-01"), cal.num_days)
        with self.assertRaises(ValueError):
            TradingCalendar(dt.date(2026, 1, 24), dt.date(2026, 1, 25))


class TestAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = SimulationConfig.v4_preset(max_days=48, slices_per_day=1, record_decisions=True)
        cls.res = SimulationEngine(cfg).run()

    def test_expiry_uses_the_actual_cash_price(self):
        df = self.res.daily_df
        exp = df["m1_dte"].eq(0)
        avg = df["spot_index"].rolling(5).mean()
        self.assertEqual(exp.sum(), 2)
        np.testing.assert_allclose(df.loc[exp, "expiry_settlement"], avg[exp].round(2))
        gap = df.loc[exp, "M1_price"] - df.loc[exp, "expiry_settlement"]
        facts = compute_stylized_facts(self.res)
        self.assertAlmostEqual(facts["mean_expiry_abs_settlement_gap_usd"], gap.abs().mean())
        self.assertAlmostEqual(facts["mean_expiry_abs_basis_usd"], df.loc[exp, "basis_m1"].abs().mean())
        self.assertTrue(all(audit_result(self.res).values()))

    def test_lags_keep_gaps_at_rolls_and_20_day_vol_is_causal(self):
        df = self.res.daily_df
        grid = df.M1_price.pct_change(fill_method=None).where(df.M1_sym.eq(df.M1_sym.shift()))
        facts = compute_stylized_facts(self.res)
        self.assertAlmostEqual(facts["ret_autocorr_1"], grid.corr(grid.shift(1)))
        self.assertAlmostEqual(facts["abs_ret_autocorr_5"], grid.abs().corr(grid.abs().shift(5)))
        self.assertNotAlmostEqual(facts["ret_autocorr_1"], continuous_m1_returns(df).autocorr(1))
        vol = grid.shift(1).rolling(20, min_periods=10).std(ddof=0) * np.sqrt(252)
        np.testing.assert_allclose(df.realized_vol_20d, vol.fillna(.30).clip(.10, 2.0))

    def test_corrupted_counts_and_unreported_flows_are_flagged(self):
        df = self.res.daily_df.copy()
        df.loc[0, "implied_spread_volume"] += 1
        df.loc[0, "liq_contracts"] += 1
        df.loc[0, "M1_vol"] += 1
        df.loc[0, "expiry_settlement"] = 1.0
        df.loc[df.index[-1], "fee_pool"] += 2.5
        checks = audit_result(replace(self.res, daily_df=df))
        for name in ("spread_accounting", "liquidation_accounting_exact", "volume_by_leg",
                     "cash_settlement_reference", "pnl_vs_exchange_funds"):
            self.assertFalse(checks[name], name)

    def test_m1_quote_gaps_partition_by_side_and_stage(self):
        df = pd.DataFrame({
            "M1_bid_after_mm": [None, 2, 2, None, 2, None],
            "M1_ask_after_mm": [3] * 6,
            "M1_bid_before_arb": [None, 2, 2, 2, 2, 2],
            "M1_ask_before_arb": [3, None, 3, 3, 3, 3],
            "M1_bid": [None, 2, None, 2, 2, None],
            "M1_ask": [3, None, None, 3, 3, 3],
            "m1_dte": [2, 1, 0, 20, 19, 18],
        })
        self.assertEqual(m1_liquidity_diagnostics(df), {
            "missing_at_close": 4, "missing_bid_only": 2, "missing_ask_only": 1,
            "missing_both": 1, "missing_all_three_snapshots": 1, "lost_before_arbitrage": 1,
            "lost_after_pre_arbitrage_snapshot": 2,
            "two_sided_after_mm_but_incomplete_at_close": 2, "restored_by_close": 1,
            "missing_at_expiry": 1, "longest_run_sessions": 3,
        })

    def test_m1_snapshots_agree_with_spread_and_reject_crossed_quotes(self):
        df = self.res.daily_df.copy()
        self.assertEqual(m1_liquidity_diagnostics(df)["missing_at_close"], int(df.M1_spread.isna().sum()))
        self.assertTrue(audit_result(self.res)["m1_quote_snapshots"])
        df.loc[0, ["M1_bid_after_mm", "M1_ask_after_mm"]] = [2, 1]
        self.assertFalse(audit_result(replace(self.res, daily_df=df))["m1_quote_snapshots"])
        df = self.res.daily_df.copy()
        df.loc[0, ["M1_bid", "M1_ask", "M1_spread"]] = [2, 3, 0.50]
        self.assertFalse(audit_result(replace(self.res, daily_df=df))["m1_quote_snapshots"])

    def test_edited_per_agent_pnl_is_not_hidden_by_equal_and_opposite_errors(self):
        agents = self.res.agent_summary_df.copy()
        agents.loc[0, "total_pnl"] += 1
        agents.loc[1, "total_pnl"] -= 1
        self.assertFalse(audit_result(replace(self.res, agent_summary_df=agents))["pnl_vs_daily"])
