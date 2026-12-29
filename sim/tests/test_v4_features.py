"""Comprehensive unit tests for all CORTEX v4 mechanisms (Phases 1, 2, and 3)."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cortex_sim.agents.base import PhysicalLedger
from cortex_sim.agents.hedger import NeocloudAgent
from cortex_sim.agents.oracle import OpenAICompatibleOracle, RuleBasedOracle
from cortex_sim.agents.prompts import build_prompt_bundle
from cortex_sim.agents.risk_officer import CrisisRiskOfficerAgent
from cortex_sim.agents.speculator import MacroFundAgent
from cortex_sim.calendar import TradingCalendar
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.exchange import Exchange, ExchangeConfig
from cortex_sim.macro.events import anonymize_event_text, build_event_catalog
from cortex_sim.macro.info_bus import InfoBus
from cortex_sim.types import (
    AgentRole,
    OrderType,
    SPREAD_PAIR_IDS,
    Side,
    StrategyContext,
    StrategyDirective,
    WakeupReason,
    usd_to_micro,
)


class TestV4Features(unittest.TestCase):
    def test_native_calendar_spread_book_and_fuzz_conservation(self):
        cal = TradingCalendar()
        ex = Exchange(cal, ExchangeConfig(init_insurance_fund_usd=250_000.0, enable_native_spreads=True, fast_ema=True))
        rng = np.random.default_rng(404)
        agents = [f"A{i}" for i in range(10)]
        for a in agents:
            ex.register_account(a, float(rng.uniform(40_000.0, 200_000.0)))
        syms = cal.active_symbols(5)
        for idx, s in enumerate(syms):
            ex.list_contract(cal.contracts[s], usd_to_micro(3.10 - 0.05 * idx))
        ex.sync_spread_books(5)
        self.assertEqual(set(ex.spread_books.keys()), set(SPREAD_PAIR_IDS))

        # Direct resting spread match + symmetric leg update + exact conservation
        ex.submit_spread_order("A0", "M1-M2", Side.SELL, 10, OrderType.POST_ONLY, spread_price=usd_to_micro(0.06))
        _, filled = ex.submit_spread_order("A1", "M1-M2", Side.BUY, 10, OrderType.IOC, spread_price=usd_to_micro(0.06))
        self.assertEqual(filled, 10)
        self.assertEqual(ex.accounts["A1"].qty(syms[0]), 10)
        self.assertEqual(ex.accounts["A1"].qty(syms[1]), -10)
        self.assertEqual(ex.accounts["A0"].qty(syms[0]), -10)
        self.assertEqual(ex.accounts["A0"].qty(syms[1]), 10)
        ex.assert_conservation("after direct spread fill")

        # 3,000 mixed outright + native spread + liquidation + MTM fuzz steps -> ALWAYS 0 conservation error!
        for step in range(3000):
            a = agents[int(rng.integers(0, len(agents)))]
            if rng.random() < 0.45:
                pid = SPREAD_PAIR_IDS[int(rng.integers(0, len(SPREAD_PAIR_IDS)))]
                sb = ex.spread_books[pid]
                mark_sp = ex.books[sb.near_symbol].mark_price - ex.books[sb.far_symbol].mark_price
                sp = mark_sp + usd_to_micro(float(rng.normal(0.0, 0.04)))
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                ot = [OrderType.POST_ONLY, OrderType.LIMIT, OrderType.IOC, OrderType.MARKET][int(rng.integers(0, 4))]
                ex.submit_spread_order(a, pid, side, int(rng.integers(1, 12)), ot, spread_price=sp)
            else:
                s = syms[int(rng.integers(0, len(syms)))]
                mid = ex.books[s].mark_price / 1_000_000.0
                p = usd_to_micro(mid + float(rng.normal(0.0, 0.06)))
                side = Side.BUY if rng.random() < 0.5 else Side.SELL
                ot = [OrderType.POST_ONLY, OrderType.LIMIT, OrderType.IOC][int(rng.integers(0, 3))]
                ex.submit_order(a, s, side, int(rng.integers(1, 12)), ot, price=p)
            if step % 200 == 0:
                ex.check_liquidations()
                ex.assert_conservation(f"v4 fuzz step {step}")
            if step % 600 == 0:
                ex.end_of_day_mtm()
                ex.assert_conservation(f"v4 fuzz mtm {step}")
        ex.assert_conservation("v4 spread fuzz end")
        self.assertGreater(ex.total_spread_volume, 50)

    def test_liquidation_count_matches_liquidation_events_exactly(self):
        cal = TradingCalendar()
        ex = Exchange(cal, ExchangeConfig(init_insurance_fund_usd=50_000.0))
        ex.register_account("POOR", 5_000.0)
        ex.register_account("RICH", 200_000.0)
        sym = cal.active_symbols(0)[0]
        ex.list_contract(cal.contracts[sym], usd_to_micro(3.00))
        ex.submit_order("RICH", sym, Side.BUY, 8, OrderType.LIMIT, usd_to_micro(3.00))
        ex.submit_order("POOR", sym, Side.SELL, 8, OrderType.LIMIT, usd_to_micro(3.00))
        # Breach MM slightly (eq > 0, empty book so market order closes 0 contracts -> MUST NOT increment liquidation_count!)
        ex.books[sym].mark_price = usd_to_micro(3.40)
        ex.books[sym].ema_price = usd_to_micro(3.40)
        ex.books[sym].last_trade = usd_to_micro(3.40)
        evs = ex.check_liquidations()
        self.assertEqual(len(evs), ex.accounts["POOR"].liquidation_count)

    def test_intraday_emergency_wire_and_debt_covenants(self):
        cal = TradingCalendar()
        ex = Exchange(cal)
        sym = cal.active_symbols(0)[0]
        ex.list_contract(cal.contracts[sym], usd_to_micro(3.00))
        ex.register_account("MM", 5_000_000.0)
        nc = NeocloudAgent(
            agent_id="NC_TEST",
            name="TestCloud",
            persona="test",
            init_futures_cash=100_000.0,
            physical=PhysicalLedger(
                operating_cash=2_000_000.0,
                credit_limit=1_000_000.0,
                debt_principal=50_000_000.0,
                monthly_gpu_contracts=500.0,
            ),
            rng=np.random.default_rng(1),
        )
        nc.v4_mode = True
        ex.register_account("NC_TEST", 100_000.0)
        ex.submit_order("MM", sym, Side.BUY, 150, OrderType.LIMIT, usd_to_micro(3.00))
        ex.submit_order("NC_TEST", sym, Side.SELL, 150, OrderType.LIMIT, usd_to_micro(3.00))

        # Rally puts futures equity below MM while firm has $2M operating cash -> emergency wire rescues it!
        ex.books[sym].mark_price = usd_to_micro(3.55)
        ex.books[sym].ema_price = usd_to_micro(3.55)
        ex.books[sym].last_trade = usd_to_micro(3.55)
        wired = nc.emergency_intraday_margin_transfer(ex)
        self.assertGreater(wired, 50_000.0)
        self.assertGreater(nc.physical.emergency_transfers, 0)
        ex.assert_conservation("after emergency wire")

        # Now exhaust corporate cash & credit -> covenant breach -> bridge rescue -> insolvency on 2nd failure
        nc.physical.operating_cash = -600_000.0
        nc.physical.credit_drawn = nc.physical.credit_limit
        ev1 = nc.evaluate_covenant_or_redemption(30, ex)
        self.assertEqual(ev1, "BRIDGE_RESCUE")
        self.assertEqual(nc.physical.restructuring_count, 1)
        self.assertFalse(nc.physical.is_insolvent)

        nc.physical.operating_cash = -600_000.0
        nc.physical.credit_drawn = nc.physical.credit_limit
        ev2 = nc.evaluate_covenant_or_redemption(60, ex)
        self.assertEqual(ev2, "INSOLVENCY")
        self.assertTrue(nc.physical.is_insolvent)
        self.assertTrue(ex.accounts["NC_TEST"].is_bankrupt)

    def test_masked_v4_event_anonymizer_zero_leaks(self):
        cal = TradingCalendar()
        events = build_event_catalog(cal, scenario="baseline")
        forbidden = [
            r"\bOpenAI\b", r"\bDeepSeek\b", r"\bNVIDIA\b", r"\bTSMC\b", r"\bCoWoS\b",
            r"\bH100\b", r"\bH200\b", r"\bB200\b", r"\bB300\b", r"\bGB200\b",
            r"\bBlackwell\b", r"\bHopper\b", r"\bRubin\b", r"\bFOMC\b", r"\bSVB\b",
            r"\bERCOT\b", r"\bPJM\b", r"\bLlama\b", r"\bClaude\b", r"\bSora\b",
            r"\bGPT-4", r"\bTaiwan\b", r"\bTexas\b", r"\b202[3-7]\b", r"\bCX2[3-7]\d{2}\b",
        ]
        rxs = [re.compile(p, flags=re.IGNORECASE) for p in forbidden]
        for ev in events:
            ha = anonymize_event_text(ev.headline)
            da = anonymize_event_text(ev.detail)
            self.assertGreater(len(ha), 15)
            for rx in rxs:
                self.assertIsNone(rx.search(ha), f"Leak in headline_anon of {ev.event_id}: {ha}")
                self.assertIsNone(rx.search(da), f"Leak in detail_anon of {ev.event_id}: {da}")

    def test_multihop_cheap_talk_and_reputation_penalty(self):
        cal = TradingCalendar()
        events = build_event_catalog(cal)
        bus = InfoBus(cal, events, seed=11, enable_multihop=True)
        bus.register_agent("NC_1", AgentRole.NEOCLOUD)
        bus.register_agent("FUND_1", AgentRole.MACRO_FUND)
        bus.register_agent("RTL_1", AgentRole.RETAIL)

        class DummyAgent:
            public_credibility = 0.80

        amap = {"NC_1": DummyAgent()}
        # Publish false bullish supply-tight statement when spot actually falls -15% over next 15 days
        stmt = bus.publish_cheap_talk(10, "NC_1", AgentRole.NEOCLOUD, "SUPPLY_TIGHT", 0.8, 0.80, spot_now=4.00)
        self.assertIsNotNone(stmt)
        inbox11 = bus.deliver_day(11)
        self.assertTrue(any(e.source_tier == "PARTICIPANT_STATEMENT" for e in inbox11.get("FUND_1", [])))
        self.assertFalse(any(e.source_tier == "PARTICIPANT_STATEMENT" for e in inbox11.get("NC_1", [])))
        # 15 days later (day 26), spot dropped to 3.20 -> contradicted -> credibility decays!
        bus.evaluate_cheap_talk_reputation(26, spot_now=3.20, agent_map=amap)
        self.assertLess(amap["NC_1"].public_credibility, 0.70)

    def test_v4_parallel_fanout_without_prime_and_resume_cache(self):
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "v4_cache.jsonl"
            call_count = 0

            class FastMockOracle(OpenAICompatibleOracle):
                def _invoke_api(self, messages):
                    nonlocal call_count
                    call_count += 1
                    payload = json.dumps({
                        "target_ratio": 0.55,
                        "tenor_weights": {"M1": 0.1, "M2": 0.3, "Q1": 0.3, "Q2": 0.2, "Q3": 0.1},
                        "curve_slope_bet": 0.2,
                        "execution_urgency": "NORMAL",
                        "execution_style": "ICEBERG_STEALTH",
                        "risk_mode": "DEFENSIVE",
                        "margin_buffer_ratio": 0.5,
                        "stop_loss_pct": 0.12,
                        "capex_adjustment": -0.2,
                        "demand_adjustment": 0.0,
                        "spread_targets": {"M1-M2": 0.4},
                        "predator_mode": "STAND_ASIDE",
                        "public_statement": {"stance": "NONE", "intensity": 0.0},
                        "memory_lesson": "Watch COT crowding before roll window.",
                        "confidence": 0.8,
                        "rationale": "V4 full schema test.",
                    })
                    usage = SimpleNamespace(prompt_tokens=2000, completion_tokens=500)
                    return payload, "think", usage

            ctxs = []
            for i in range(6):
                ctxs.append(
                    StrategyContext(
                        agent_id=f"AG_{i}",
                        agent_name=f"Agent {i}",
                        role=AgentRole.MACRO_FUND,
                        persona="Test fund",
                        day_idx=50,
                        date_str="2023-03-14",
                        trigger_reason=WakeupReason.MONTHLY_REVIEW,
                        portfolio={"equity_usd": 1e6, "wallet_usd": 1e6, "im_usd": 1e5, "mm_usd": 5e4, "margin_util": 0.1, "mm_buffer": 0.95, "drawdown": 0.0, "net_contracts": 0, "gross_contracts": 0},
                        positions_by_slot={s: 0 for s in ("M1", "M2", "Q1", "Q2", "Q3")},
                        physical_state={},
                        curve=[{"slot": s, "symbol": f"CX230{j+4}", "dte": 20 + 25 * j, "mark_usd": 3.5, "spread_usd": 0.04, "basis_vs_spot": 0.0, "oi": 500, "vol": 100} for j, s in enumerate(("M1", "M2", "Q1", "Q2", "Q3"))],
                        spot_index=3.5,
                        spot_ret_20d=0.05,
                        spot_ret_60d=0.10,
                        realized_vol_20d=0.30,
                        fed_rate_public=0.045,
                        private_utilization_est=None,
                        crunch_spread_usd=None,
                        news_inbox=[],
                        recent_memory=[],
                        prompt_profile="v4",
                    )
                )

            o1 = FastMockOracle(model="mock-v4", api_key="k", cache_path=cpath, mask_mode="masked_v4", max_concurrency=9, prime_first=False)
            res1 = o1.batch_decide(ctxs)
            self.assertEqual(len(res1), 6)
            self.assertEqual(call_count, 6)
            self.assertEqual(res1[0].execution_style, "ICEBERG_STEALTH")
            self.assertEqual(res1[0].spread_targets.get("M1-M2"), 0.4)
            self.assertIn("COT", res1[0].memory_lesson)

            # Reload from disk cache -> 0 new API calls!
            o2 = FastMockOracle(model="mock-v4", api_key="k", cache_path=cpath, mask_mode="masked_v4", max_concurrency=9, prime_first=False)
            res2 = o2.batch_decide(ctxs)
            self.assertEqual(call_count, 6)
            self.assertEqual(o2.stats.local_disk_cache_hits, 6)
            self.assertEqual(res2[0].source, "llm_cache")

    def test_v4_e2e_short_smoke_conservation_and_episodic_memory(self):
        cfg = SimulationConfig.v4_preset(seed=17, slices_per_day=2, record_decisions=True, label="V4_UnitSmoke")
        res = SimulationEngine(cfg).run()
        self.assertEqual(res.max_abs_conservation_err, 0)
        self.assertEqual(int(res.daily_df["liq_count"].sum()), len(res.liquidations_df))
        self.assertEqual(len(res.liquidations_df), int(res.agent_summary_df["liquidations"].sum()))
        self.assertGreater(int(res.daily_df["spread_volume"].sum()), 500)
        self.assertGreater(len(res.lifecycle_events), 10)
        # Verify endogenous onboarding happened in stages (active agents grew from cold start to full 84)
        self.assertLess(int(res.daily_df["active_agents"].iloc[0]), 40)
        self.assertEqual(int(res.daily_df["active_agents"].iloc[-1]), 84)
        # Verify closing spreads are preserved (not wiped to NaN by Day-order sweep!)
        self.assertLess(int(res.daily_df["M1_spread"].isna().sum()), 25)
        self.assertGreater(float(res.daily_df["M1_spread"].mean()), 0.005)
        # Verify episodic memory populated
        self.assertGreater(int(res.agent_summary_df["episodic_lessons"].sum()), 0)

    def test_v4_1_no_phantom_order_stacking_on_passive_ladder_and_iceberg(self):
        cal = TradingCalendar()
        ex = Exchange(cal, ExchangeConfig(enable_native_spreads=True, fast_ema=True))
        syms = cal.active_symbols(10)
        for idx, s in enumerate(syms):
            ex.list_contract(cal.contracts[s], usd_to_micro(4.00 - 0.05 * idx))
        ex.sync_spread_books(10)
        ex.register_account("MM", 5_000_000.0)
        # Wide spread (>1.2%) so ICEBERG_STEALTH falls into resting LIMIT branch & PASSIVE_LADDER uses POST_ONLY
        ex.submit_order("MM", syms[0], Side.BUY, 50, OrderType.POST_ONLY, usd_to_micro(3.85))
        ex.submit_order("MM", syms[0], Side.SELL, 50, OrderType.POST_ONLY, usd_to_micro(4.15))

        nc = NeocloudAgent(
            agent_id="NC_STACK",
            name="NoStackCloud",
            persona="test",
            init_futures_cash=1_000_000.0,
            physical=PhysicalLedger(operating_cash=5_000_000.0, monthly_gpu_contracts=200.0),
            rng=np.random.default_rng(7),
        )
        nc.v4_mode = True
        ex.register_account("NC_STACK", 1_000_000.0)
        snap = ex.build_snapshot(10, 0, 4.00, [4.00] * 10, 0.30, 0.05, 0.0)

        # Call _execute_delta 15 times in PASSIVE_LADDER & ICEBERG_STEALTH without fills -> resting qty MUST NEVER stack!
        for _ in range(8):
            nc._execute_delta(ex, snap, syms[0], 14, urgency="PATIENT", max_slice_qty=14, execution_style="PASSIVE_LADDER")
        resting_qty = sum(o.remaining for o in ex.books[syms[0]].orders.values() if o.agent_id == "NC_STACK")
        self.assertGreater(resting_qty, 0)
        self.assertLessEqual(resting_qty, 14)

        for _ in range(8):
            nc._execute_delta(ex, snap, syms[0], 12, urgency="NORMAL", max_slice_qty=12, execution_style="ICEBERG_STEALTH")
        resting_qty2 = sum(o.remaining for o in ex.books[syms[0]].orders.values() if o.agent_id == "NC_STACK")
        self.assertGreater(resting_qty2, 0)
        self.assertLessEqual(resting_qty2, 12)

        # EOD Day-order sweep clears 100% of resting orders across all outright & spread books
        ex.cancel_all_resting_orders()
        self.assertEqual(sum(len(b.orders) for b in ex.books.values()), 0)

    def test_v4_1_risk_officer_never_halts_m1_and_respects_bounds(self):
        raw = StrategyDirective(
            target_ratio=0.0,
            tenor_weights={"M1": 0.2, "M2": 0.2, "Q1": 0.2, "Q2": 0.2, "Q3": 0.2},
            risk_override={"spread_mult": 3.5, "size_mult": 0.15, "inventory_cap_mult": 0.10, "halted_slots": ["M1", "M2", "Q1"]},
        ).sanitized(is_hedger=False)
        self.assertNotIn("M1", raw.risk_override["halted_slots"])
        self.assertLessEqual(len(raw.risk_override["halted_slots"]), 1)
        self.assertLessEqual(raw.risk_override["spread_mult"], 2.0)
        self.assertGreaterEqual(raw.risk_override["size_mult"], 0.45)
        self.assertGreaterEqual(raw.risk_override["inventory_cap_mult"], 0.50)

        arb_ro = CrisisRiskOfficerAgent("RISK_ARB", "Arb CRO", "test", AgentRole.ARBITRAGEUR, np.random.default_rng(1))
        arb_ro.apply_new_directive(100, raw)
        ov100 = arb_ro.active_override(100)
        self.assertNotIn("M1", ov100["halted_slots"])
        self.assertNotIn("M2", ov100["halted_slots"])
        # Auto-reverts cleanly after 3 trading days
        ov104 = arb_ro.active_override(104)
        self.assertEqual(ov104["spread_mult"], 1.0)
        self.assertEqual(ov104["halted_slots"], [])

    def test_v4_1_expiry_settlement_corporate_wire_and_exact_liq_accounting(self):
        cal = TradingCalendar()
        ex = Exchange(cal, ExchangeConfig(init_insurance_fund_usd=500_000.0))
        sym = cal.active_symbols(0)[0]
        ex.list_contract(cal.contracts[sym], usd_to_micro(5.00))
        ex.register_account("MM", 10_000_000.0)
        ex.register_account("POOR_RTL", 50_000.0)

        nc = NeocloudAgent(
            agent_id="NC_RICH",
            name="RichCloud",
            persona="test",
            init_futures_cash=100_000.0,
            physical=PhysicalLedger(operating_cash=50_000_000.0, credit_limit=10_000_000.0, monthly_gpu_contracts=500.0),
            rng=np.random.default_rng(2),
        )
        nc.v4_mode = True
        ex.register_account("NC_RICH", 100_000.0)

        # Both NC_RICH and POOR_RTL hold long M1 at $5.00, then expiry settles at $3.00 (-$2,000/contract!)
        ex.submit_order("MM", sym, Side.SELL, 140, OrderType.LIMIT, usd_to_micro(5.00))
        ex.submit_order("NC_RICH", sym, Side.BUY, 100, OrderType.LIMIT, usd_to_micro(5.00))   # -$200k PnL -> -$100k eq
        ex.submit_order("POOR_RTL", sym, Side.BUY, 40, OrderType.LIMIT, usd_to_micro(5.00))   # -$80k PnL -> -$30k eq

        # Step 1: Settle without premature bankruptcy, let cash-rich hedger wire cash from $50M operating_cash!
        ex.settle_expiring_contract(sym, usd_to_micro(3.00), cover_deficits=False)
        nc.handle_margin_transfer(ex)
        post_liqs = ex.finalize_post_settlement_deficits()

        # NC_RICH survived cleanly by wiring from $50M operating_cash!
        self.assertFalse(ex.accounts["NC_RICH"].is_bankrupt)
        self.assertGreater(ex.equity("NC_RICH"), 0)
        self.assertEqual(ex.accounts["NC_RICH"].liquidation_count, 0)
        # POOR_RTL went bankrupt via IF AND liquidation_count matches len(liquidations) 1-to-1!
        self.assertTrue(ex.accounts["POOR_RTL"].is_bankrupt)
        self.assertEqual(len(post_liqs), 1)
        self.assertEqual(ex.accounts["POOR_RTL"].liquidation_count, 1)
        self.assertEqual(sum(a.liquidation_count for a in ex.accounts.values()), len(ex.liquidations))
        ex.assert_conservation("after post-settlement corporate wire & deficit cover")

    def test_v4_1_macro_fund_unified_spread_and_outright_no_conflict(self):
        cal = TradingCalendar()
        ex = Exchange(cal, ExchangeConfig(enable_native_spreads=True, fast_ema=True))
        syms = cal.active_symbols(10)
        for idx, s in enumerate(syms):
            ex.list_contract(cal.contracts[s], usd_to_micro(3.50))
        ex.sync_spread_books(10)
        ex.register_account("MM", 20_000_000.0)
        mf = MacroFundAgent("FUND_T", "TestMacro", "test", 10_000_000.0, np.random.default_rng(3))
        mf.v4_mode = True
        mf.enable_native_spreads = True
        mf.enable_microstructure_v4 = True
        ex.register_account("FUND_T", 10_000_000.0)
        mf.directive = StrategyDirective(
            target_ratio=0.0,
            tenor_weights={"M1": 0.1, "M2": 0.25, "Q1": 0.30, "Q2": 0.25, "Q3": 0.10},
            spread_targets={"M2-Q1": 0.40, "Q1-Q2": -0.30},
            execution_style="ICEBERG_STEALTH",
            execution_urgency="NORMAL",
            risk_mode="NEUTRAL",
        ).sanitized(is_hedger=False)

        # Provide 2-sided MM liquidity on outrights and spreads over 10 slices
        for sl in range(10):
            ex.cancel_all_for_agent("MM")
            for s in syms:
                ex.submit_order("MM", s, Side.BUY, 300, OrderType.POST_ONLY, usd_to_micro(3.49))
                ex.submit_order("MM", s, Side.SELL, 300, OrderType.POST_ONLY, usd_to_micro(3.51))
            for pid in SPREAD_PAIR_IDS:
                ex.submit_spread_order("MM", pid, Side.BUY, 150, OrderType.POST_ONLY, usd_to_micro(-0.01))
                ex.submit_spread_order("MM", pid, Side.SELL, 150, OrderType.POST_ONLY, usd_to_micro(0.01))
            snap = ex.build_snapshot(10, sl * 2 % 6, 3.50, [3.50] * 45, 0.25, 0.045, 0.0)
            mf.act(ex, snap)

        # Verify M2 > 0, Q1 < 0, Q2 > 0 (net belly short butterfly from +M2-Q1 and -Q1-Q2!) AND M1 near 0!
        acc = ex.accounts["FUND_T"]
        self.assertEqual(acc.qty(syms[0]), 0)
        self.assertGreater(acc.qty(syms[1]), 40)
        self.assertLess(acc.qty(syms[2]), -60)
        self.assertGreater(acc.qty(syms[3]), 30)
        ex.assert_conservation("after macro unified spread execution")


if __name__ == "__main__":
    unittest.main()
