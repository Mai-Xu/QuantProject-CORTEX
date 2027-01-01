"""Comprehensive unit & integration tests for CORTEX v4.3 bug fixes and five institutional design switches."""

from __future__ import annotations

import re
import unittest

import numpy as np

from cortex_sim.agents.base import PhysicalLedger
from cortex_sim.agents.hedger import NeocloudAgent
from cortex_sim.agents.oracle import ReplayOracle, RuleBasedOracle, _validate_response
from cortex_sim.agents.prompts import build_prompt_bundle
from cortex_sim.analytics import compute_ifrs9_hedge_effectiveness
from cortex_sim.calendar import TradingCalendar
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.exchange import Exchange, ExchangeConfig
from cortex_sim.types import (
    AgentRole,
    OrderStatus,
    OrderType,
    SCALE,
    Side,
    StrategyContext,
    StrategyDirective,
    WakeupReason,
    resolve_halted_slots_for_active,
    resolve_spread_targets_to_slots,
    usd_to_micro,
)
from cortex_sim.validation import audit_result

FORBIDDEN_MASKED_RX = [
    re.compile(p, flags=re.IGNORECASE)
    for p in (
        r"\b202[3-7]-\d{2}-\d{2}\b",
        r"\bCX2[3-7]\d{2}\b",
        r"\bOpenAI\b",
        r"\bDeepSeek\b",
        r"\bNVIDIA\b",
        r"\bTSMC\b",
        r"\bH100\b",
        r"\bB200\b",
        r"\bB300\b",
        r"\bBlackwell\b",
        r"\bFOMC\b",
        r"\bERCOT\b",
    )
]


class TestV43Institutional(unittest.TestCase):
    def test_calendar_sparse_and_dense_and_split(self) -> None:
        cal_sparse = TradingCalendar(listing_mode="sparse_quarterly_24m")
        self.assertEqual(len(cal_sparse.slot_names), 10)
        self.assertEqual(cal_sparse.slot_names, ("M1", "M2", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"))
        # Far Q8 contract spans ~24+ months (>450 trading days)
        s2sym, _ = cal_sparse.slot_map(0)
        self.assertGreater(cal_sparse.dte(s2sym["Q8"], 0), 450)

        cal_dense = TradingCalendar(listing_mode="dense_monthly_24m")
        self.assertEqual(len(cal_dense.slot_names), 24)
        self.assertEqual(cal_dense.slot_names[0], "M1")
        self.assertEqual(cal_dense.slot_names[-1], "M24")

        cal_split = TradingCalendar(listing_mode="sparse_quarterly_24m", split_gpu_models=True)
        self.assertEqual(len(cal_split.slot_names), 20)
        self.assertTrue(all(s.startswith("G1_") for s in cal_split.slot_names[:10]))
        self.assertTrue(all(s.startswith("G2_") for s in cal_split.slot_names[10:]))

    def test_p0_transfer_adjusted_drawdown_and_working_floor(self) -> None:
        """Sweeping excess futures profit back to operating cash must NEVER produce fake -99% DD or $5k deadlock."""
        cfg = SimulationConfig.v4_3_preset(arm="nodfb", seed=42, max_days=180, record_decisions=True)
        res = SimulationEngine(cfg).run()
        checks = audit_result(res)
        self.assertTrue(all(checks.values()), f"Audit failed: {checks}")
        ag = res.agent_summary_df.set_index("agent_id")
        for lab in ("LAB_FRONTIER", "LAB_INFERENCE", "LAB_OPEN", "LAB_VIDEO"):
            # Working capital floor keeps solvent AI Labs well above $5k deadlock!
            self.assertGreater(ag.loc[lab, "final_futures_equity"], 250_000.0, f"{lab} equity collapsed")
        # Check no fake -90% drawdown reported in decisions when futures_pnl is modest
        for rec in res.decisions:
            if rec["agent_id"] == "LAB_FRONTIER":
                self.assertNotIn("-99.", rec.get("prompt", ""))

    def test_nodfb_physical_exogeneity_and_zero_adjustments(self) -> None:
        cfg_a = SimulationConfig.v4_3_preset(arm="nodfb", seed=42, max_days=90, record_decisions=True)
        cfg_b = SimulationConfig.v4_3_preset(arm="nodfb", seed=42, max_days=90, listing_mode="classic_5")
        res_a = SimulationEngine(cfg_a).run()
        res_b = SimulationEngine(cfg_b).run()
        for col in ("spot_true", "k_active", "total_demand", "utilization", "capex_mult_ema", "demand_mult_ema"):
            diff = float(np.max(np.abs(res_a.daily_df[col].to_numpy() - res_b.daily_df[col].to_numpy())))
            self.assertEqual(diff, 0.0, f"No-DFB physical series {col} leaked futures state (diff={diff})")
        for rec in res_a.decisions:
            self.assertEqual(rec["capex_adjustment"], 0.0)
            self.assertEqual(rec["demand_adjustment"], 0.0)

    def test_all_five_institutional_arms_zero_conservation_and_audit(self) -> None:
        arms = [
            "baseline_dfb",
            "warehouse_im_plus_vm_repo",
            "cot_realtime",
            "cot_opaque",
            "term_dense_monthly",
            "multigen_split",
            "multigen_naive",
            "manip_weak_gov",
            "manip_cortex_gov",
        ]
        for arm in arms:
            with self.subTest(arm=arm):
                cfg = SimulationConfig.v4_3_preset(arm=arm, seed=42, max_days=75, record_decisions=True)
                res = SimulationEngine(cfg).run()
                self.assertEqual(res.max_abs_conservation_err, 0, f"{arm} violated zero-sum conservation!")
                checks = audit_result(res)
                self.assertTrue(all(checks.values()), f"{arm} failed audit: {checks}")
                if arm == "manip_weak_gov":
                    self.assertGreater(res.daily_df["index_manip_bps"].abs().max(), 100.0)
                if arm == "manip_cortex_gov":
                    self.assertGreater(res.daily_df["outlier_trimmed"].sum(), 0)
                    # CORTEX outlier trimming & 20% cap crush quote-skewing impact vs weak gov!
                    self.assertLess(res.daily_df["index_manip_bps"].abs().mean(), 50.0)

    def test_v43_masked_prompt_zero_leakage_and_strict_replay(self) -> None:
        oracle = RuleBasedOracle()
        cfg = SimulationConfig.v4_3_preset(arm="baseline_dfb", seed=42, max_days=65, oracle=oracle, record_decisions=True)
        cfg.oracle = oracle
        engine = SimulationEngine(cfg)
        engine.recorder.mask_mode = "masked_v4"  # type: ignore[union-attr]
        res = engine.run()
        self.assertGreater(len(res.decisions), 10)
        for rec in res.decisions:
            self.assertEqual(rec["prompt_version"], "v4.3")
            prompt_txt = rec["prompt"]
            self.assertIn("[INSTITUTIONAL_RULES]", prompt_txt)
            self.assertIn("[MARKET_TRAJECTORY_60D]", prompt_txt)
            for rx in FORBIDDEN_MASKED_RX:
                self.assertIsNone(rx.search(prompt_txt), f"Entity leak {rx.pattern} in {rec['agent_id']} d={rec['day_idx']}")

        # Strict bit-for-bit replay
        rep = ReplayOracle(decisions_list=res.decisions, strict=True)
        cfg2 = SimulationConfig.v4_3_preset(arm="baseline_dfb", seed=42, max_days=65, oracle=rep, record_decisions=False)
        res2 = SimulationEngine(cfg2).run()
        rep.assert_complete()
        self.assertEqual(rep.hits, len(res.decisions))
        self.assertTrue(np.allclose(res.daily_df["M1_price"], res2.daily_df["M1_price"], atol=0.0))

    def test_v43_validate_response_tolerates_role_irrelevant_nulls(self) -> None:
        ctx = StrategyContext(
            agent_id="LAB_FRONTIER",
            agent_name="ApexAI",
            role=AgentRole.AI_LAB,
            persona="Frontier lab",
            day_idx=21,
            date_str="2023-02-01",
            trigger_reason=WakeupReason.MONTHLY_REVIEW,
            portfolio={"equity_usd": 5e6, "wallet_usd": 5e6, "im_usd": 5e5, "mm_usd": 2.5e5, "margin_util": 0.1, "mm_buffer": 0.95, "drawdown": 0.0, "net_contracts": 0, "gross_contracts": 0},
            positions_by_slot={},
            physical_state={},
            curve=[],
            spot_index=4.5,
            spot_ret_20d=0.0,
            spot_ret_60d=0.0,
            realized_vol_20d=0.3,
            fed_rate_public=0.045,
            private_utilization_est=None,
            crunch_spread_usd=1.2,
            news_inbox=[],
            recent_memory=[],
            prompt_profile="v4.3",
        )
        payload = {
            "target_ratio": 0.65,
            "tenor_weights": {"M1": 0.15, "M2": 0.25, "Q1": 0.30, "Q2": 0.20, "Q3": 0.10},
            "curve_slope_bet": None,         # benign null for AI_LAB
            "execution_urgency": "NORMAL",
            "execution_style": "TWAP_NORMAL",
            "risk_mode": "NEUTRAL",
            "margin_buffer_ratio": 0.35,
            "stop_loss_pct": 0.15,
            "capex_adjustment": None,        # benign null for AI_LAB
            "demand_adjustment": -0.10,
            "spread_targets": None,          # benign null
            "predator_mode": None,           # benign null for AI_LAB
            "public_statement": None,        # benign null
            "memory_lesson": None,           # benign null
            "confidence": 0.75,
            "rationale": "Test rationale.",
        }
        _validate_response(payload, ctx)
        self.assertEqual(payload["capex_adjustment"], 0.0)
        self.assertEqual(payload["curve_slope_bet"], 0.0)
        self.assertEqual(payload["spread_targets"], {})
        self.assertEqual(payload["memory_lesson"], "")

    def test_m2_repo_never_shields_operating_insolvency_and_preserves_cash_floor(self) -> None:
        """Unused clearinghouse VM repo must NOT mask off-exchange operating cash exhaustion or inflate liquid_available."""
        cal = TradingCalendar(listing_mode="sparse_quarterly_24m")
        ex = Exchange(cal, ExchangeConfig(warehouse_collateral_mode="im_plus_vm_repo"))
        ex.register_account("NC_TEST", 1_500_000.0)

        led = PhysicalLedger(
            operating_cash=1_500_000.0,
            credit_limit=1_000_000.0,
            debt_principal=80_000_000.0,
            monthly_gpu_contracts=1_200.0,
            warehouse_repo_limit=2_500_000.0,
        )
        # General operating liquidity excludes VM-only warehouse repo facility
        self.assertAlmostEqual(led.liquid_available, 2_500_000.0)
        self.assertAlmostEqual(led.margin_liquidity_available, 5_000_000.0)

        # Pulling variation margin with cash_reserve_floor taps VM repo before depleting core working cash floor!
        got = led.pull_cash(800_000.0, allow_warehouse_repo=True, cash_reserve_floor=1_200_000.0)
        self.assertAlmostEqual(got, 800_000.0)
        self.assertAlmostEqual(led.operating_cash, 1_200_000.0)
        self.assertAlmostEqual(led.warehouse_repo_drawn, 500_000.0)

        # Exhaust operating cash & revolver while leaving $2.0M unused VM repo available -> must STILL trigger rescue & insolvency!
        nc = NeocloudAgent(
            agent_id="NC_TEST",
            name="TestCloud",
            persona="Test",
            init_futures_cash=1_500_000.0,
            physical=led,
            rng=np.random.default_rng(7),
            target_cash_floor=1_000_000.0,
        )
        nc.v4_mode = True
        nc.v43_realism = True
        nc.warehouse_collateral_mode = "im_plus_vm_repo"
        led.operating_cash = -650_000.0
        led.credit_drawn = 1_000_000.0  # credit_available == 0, while warehouse_repo_available == $2.0M!

        ev1 = nc.evaluate_covenant_or_redemption(day_idx=30, exchange=ex)
        self.assertEqual(ev1, "BRIDGE_RESCUE")
        led.operating_cash = -700_000.0
        ev2 = nc.evaluate_covenant_or_redemption(day_idx=50, exchange=ex)
        self.assertEqual(ev2, "INSOLVENCY")
        self.assertTrue(led.is_insolvent)

    def test_m2_solvent_hedger_cures_liquidation_deficit_without_false_bankruptcy(self) -> None:
        """A solvent corporate hedger whose thin loose-collateral exchange wallet dips negative cures deficit from treasury."""
        cal = TradingCalendar(listing_mode="classic_5")
        ex = Exchange(cal, ExchangeConfig(enable_native_spreads=True, warehouse_collateral_mode="loose_no_haircut"))
        s2sym, _ = cal.slot_map(0)
        sym = s2sym["M1"]
        ex.list_contract(cal.contracts[sym], usd_to_micro(3.50))
        ex.register_account("HEDGER", 30_000.0)
        ex.register_account("CP", 2_000_000.0)
        ex.pledged_short_contracts["HEDGER"] = 500

        # Open 100 short contracts at $3.50
        ex.submit_order("CP", sym, Side.BUY, 100, OrderType.LIMIT, price=usd_to_micro(3.50))
        ex.submit_order("HEDGER", sym, Side.SELL, 100, OrderType.LIMIT, price=usd_to_micro(3.50))

        # Counterparty posts ask liquidity at $3.88 (+10.8% jump) so forced buyback creates a negative wallet deficit (-$8k)
        ex.books[sym].mark_price = usd_to_micro(3.85)
        ex.books[sym].ema_price = usd_to_micro(3.85)
        ex.books[sym].last_trade = usd_to_micro(3.85)
        ex.submit_order("CP", sym, Side.SELL, 150, OrderType.LIMIT, price=usd_to_micro(3.88))

        treasury_cash = [2_000_000.0]
        def cure_hook(aid: str, deficit_micro: int) -> int:
            if aid == "HEDGER" and treasury_cash[0] * SCALE >= deficit_micro:
                treasury_cash[0] -= deficit_micro / SCALE
                ex.deposit(aid, deficit_micro)
                return deficit_micro
            return 0

        ex.default_cure_hook = cure_hook
        if_before = ex.insurance_fund
        evs = ex.check_liquidations()
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0].contracts_closed, 100)
        self.assertEqual(evs[0].deficit_micro, 0)
        self.assertEqual(evs[0].covered_by_if, 0)
        self.assertGreaterEqual(ex.insurance_fund, if_before)  # Mutualized IF never drained (only grew by trade fee share)!
        self.assertFalse(ex.accounts["HEDGER"].is_bankrupt)  # Solvent company is NOT falsely marked bankrupt!
        self.assertEqual(ex.conservation_error(), 0)

    def test_dynamic_spread_targets_and_halted_slots_across_all_schedules(self) -> None:
        """Dynamic spread keys (Q3-Q4, M2-M3, G1/G2) and canonical keys (M2-Q1) validate with 0 errors and resolve cleanly."""
        sparse_slots = TradingCalendar(listing_mode="sparse_quarterly_24m").slot_names
        dense_slots = TradingCalendar(listing_mode="dense_monthly_24m").slot_names
        split_slots = TradingCalendar(listing_mode="sparse_quarterly_24m", split_gpu_models=True).slot_names

        # 1) Validator accepts native spread pairs (Q3-Q4, M2-M3, G2_Q1-G2_Q2) & PATIENT_LADDER normalization
        for slots, sp_dict, hs_list, kol_slot in (
            (sparse_slots, {"Q3-Q4": 0.4, "M1-M2": -0.2}, ["Q5"], "Q4"),
            (dense_slots, {"M2-M3": 0.35, "M2-Q1": -0.25}, ["M12"], "M6"),
            (split_slots, {"G1_M1-G1_M2": 0.3, "G2_Q2-G2_Q3": -0.4, "M2-Q1": 0.2}, ["G2_Q4"], "G2_M1"),
        ):
            curve_stub = [{"slot": s, "symbol": f"S_{i}", "dte": 30 + i * 20, "mark_usd": 3.5, "spread_usd": 0.02, "basis_vs_spot": 0.0, "oi": 100, "vol": 20} for i, s in enumerate(slots)]
            ctx_m = StrategyContext(
                agent_id="FUND_MACRO_A", agent_name="MacroA", role=AgentRole.MACRO_FUND, persona="Macro",
                day_idx=30, date_str="2023-02-15", trigger_reason=WakeupReason.MONTHLY_REVIEW,
                portfolio={"equity_usd": 5e6, "wallet_usd": 5e6, "im_usd": 0, "mm_usd": 0, "margin_util": 0.0, "mm_buffer": 1.0, "drawdown": 0.0, "net_contracts": 0, "gross_contracts": 0},
                positions_by_slot={}, physical_state={}, curve=curve_stub, spot_index=3.5,
                spot_ret_20d=0.0, spot_ret_60d=0.0, realized_vol_20d=0.3, fed_rate_public=0.05,
                private_utilization_est=None, crunch_spread_usd=None, news_inbox=[], recent_memory=[],
                prompt_profile="v4.3",
            )
            base_payload = {
                "target_ratio": 0.25,
                "tenor_weights": {"M1": 0.2, "M2": 0.2, "Q1": 0.2, "Q2": 0.2, "Q3": 0.2},
                "curve_slope_bet": 0.0,
                "execution_urgency": "PATIENT",
                "execution_style": "PATIENT_LADDER",
                "risk_mode": "NEUTRAL",
                "margin_buffer_ratio": 0.35,
                "stop_loss_pct": 0.12,
                "capex_adjustment": 0.0,
                "demand_adjustment": 0.0,
                "spread_targets": sp_dict,
                "predator_mode": "STAND_ASIDE",
                "public_statement": {"stance": "NONE", "intensity": 0.0},
                "memory_lesson": "",
                "confidence": 0.8,
                "rationale": "Curve trade.",
            }
            _validate_response(base_payload, ctx_m)
            self.assertEqual(base_payload["execution_style"], "PASSIVE_LADDER")
            san = StrategyDirective(
                target_ratio=0.25,
                tenor_weights=base_payload["tenor_weights"],
                spread_targets=sp_dict,
                risk_override={"spread_mult": 1.3, "size_mult": 0.8, "inventory_cap_mult": 0.9, "halted_slots": hs_list},
                kol_signal={"sentiment_call": 0.7, "target_slot": kol_slot, "virality": 0.6, "narrative_tag": "tag"},
            ).sanitized(is_hedger=False)
            self.assertEqual(set(san.spread_targets.keys()), set(sp_dict.keys()))
            self.assertEqual(san.risk_override["halted_slots"], hs_list)
            self.assertEqual(san.kol_signal["target_slot"], kol_slot)

        # 2) Resolver maps canonical M2-Q1 onto M2-M4 in dense monthly and BOTH G1 + G2 in split-model!
        res_dense = resolve_spread_targets_to_slots({"M2-Q1": -0.5, "Q1-Q2": 0.4}, dense_slots)
        self.assertEqual(res_dense, [("M2", "M4", -0.5), ("M4", "M7", 0.4)])
        res_split = resolve_spread_targets_to_slots({"M2-Q1": 0.5}, split_slots, suite_weights={"G1_": 0.6, "G2_": 0.4})
        self.assertEqual(len(res_split), 2)
        self.assertEqual((res_split[0][0], res_split[0][1]), ("G1_M2", "G1_Q1"))
        self.assertAlmostEqual(res_split[0][2], 0.3)
        self.assertEqual((res_split[1][0], res_split[1][1]), ("G2_M2", "G2_Q1"))
        self.assertAlmostEqual(res_split[1][2], 0.2)

        # 3) Halted-slots resolver maps Q3 -> M10 in dense monthly and protects M1/M2 for Arbitrageurs
        self.assertEqual(resolve_halted_slots_for_active(["Q3"], dense_slots, forbid_second_slot=True), ["M10"])
        self.assertEqual(resolve_halted_slots_for_active(["M1", "M2"], dense_slots, forbid_second_slot=True), [])
        self.assertEqual(resolve_halted_slots_for_active(["Q3"], split_slots, forbid_second_slot=False), ["G1_Q3", "G2_Q3"])

    def test_m5_spread_position_limit_sign_flip_and_lag_window(self) -> None:
        """submit_spread_order must enforce m1_expiry_pos_limit_share, sign-flipping BUY/SELL must clip to +/-cap, and DTE=0 has zero skew leak."""
        cal = TradingCalendar(listing_mode="classic_5")
        s2sym, _ = cal.slot_map(0)
        m1_sym, m2_sym = s2sym["M1"], s2sym["M2"]
        exp_day = cal.contracts[m1_sym].expiry_day_idx
        near_day = exp_day - 5  # DTE == 5 <= near_expiry_dte (10)

        ex = Exchange(
            cal,
            ExchangeConfig(
                enable_native_spreads=True,
                m1_expiry_pos_limit_share=0.15,
                m1_expiry_pos_limit_floor=160,
            ),
        )
        ex.day_idx = near_day
        for sym in cal.active_symbols(near_day):
            ex.list_contract(cal.contracts[sym], usd_to_micro(3.50))
        ex.sync_spread_books(near_day)

        ex.register_account("MM", 10_000_000.0)
        ex.pos_limit_exempt_agents.add("MM")
        ex.register_account("SPEC", 10_000_000.0)
        ex.register_account("GIANT", 10_000_000.0)
        ex.register_account("LAB", 10_000_000.0)
        # Producer GIANT only gets SHORT bona-fide cap (400), Consumer LAB only gets LONG bona-fide cap (500)
        ex.bona_fide_hedge_caps["GIANT"] = (Side.SELL, 400)
        ex.bona_fide_hedge_caps["LAB"] = (Side.BUY, 500)

        # 1) Outright limit caps SPEC at +160, and blocks M1-M2 spread bypass!
        ex.submit_order("MM", m1_sym, Side.SELL, 600, OrderType.LIMIT, price=usd_to_micro(3.50))
        o1, tr1 = ex.submit_order("SPEC", m1_sym, Side.BUY, 250, OrderType.LIMIT, price=usd_to_micro(3.50))
        self.assertEqual(sum(t.qty for t in tr1), 160)
        self.assertEqual(ex.accounts["SPEC"].qty(m1_sym), 160)

        # Attempt to bypass M1 limit via M1-M2 spread order -> MUST BE REJECTED!
        ex.submit_spread_order("MM", "M1-M2", Side.SELL, 100, OrderType.LIMIT, spread_price=0)
        sp_o, sp_fills = ex.submit_spread_order("SPEC", "M1-M2", Side.BUY, 80, OrderType.IOC, spread_price=usd_to_micro(0.05))
        self.assertIsNone(sp_o)
        self.assertEqual(sp_fills, 0)
        self.assertGreaterEqual(ex.pos_limit_rejections_by_agent.get("SPEC", 0), 1)

        # 2) Sign-flipping order from +160 to -160 (SELL 350 -> clipped to 320 -> final qty == -160, NOT rejected!)
        ex.submit_order("MM", m1_sym, Side.BUY, 600, OrderType.LIMIT, price=usd_to_micro(3.50))
        _, tr_flip = ex.submit_order("SPEC", m1_sym, Side.SELL, 350, OrderType.LIMIT, price=usd_to_micro(3.50))
        self.assertEqual(sum(t.qty for t in tr_flip), 320)
        self.assertEqual(ex.accounts["SPEC"].qty(m1_sym), -160)

        # 3) 1-sided bona-fide exemption: LAB can hedge LONG up to 500, whereas producer GIANT trying to go LONG is capped at 160!
        ex.submit_order("MM", m1_sym, Side.SELL, 1_000, OrderType.LIMIT, price=usd_to_micro(3.50))
        _, tr_lab = ex.submit_order("LAB", m1_sym, Side.BUY, 380, OrderType.LIMIT, price=usd_to_micro(3.50))
        self.assertEqual(sum(t.qty for t in tr_lab), 380)
        _, tr_giant_long = ex.submit_order("GIANT", m1_sym, Side.BUY, 380, OrderType.LIMIT, price=usd_to_micro(3.50))
        self.assertLessEqual(sum(t.qty for t in tr_giant_long), max(160, int(ex.books[m1_sym].open_interest * 0.15)))
        self.assertEqual(ex.conservation_error(), 0)

        # 4) Verify DTE==0 has zero giant_quote_skew leak in manip_weak_gov
        cfg_w = SimulationConfig.v4_3_preset(arm="manip_weak_gov", seed=42, max_days=45)
        res_w = SimulationEngine(cfg_w).run()
        exp_rows = res_w.daily_df[res_w.daily_df["m1_dte"] == 0]
        self.assertTrue((exp_rows["giant_quote_skew"] == 0.0).all(), "DTE=0 leaked giant_quote_skew into post-expiry spot_index!")

    def test_ifrs9_roll_adjusted_effectiveness_eliminates_roll_jump_artifact(self) -> None:
        """Roll-adjusted IFRS-9 R^2 recovers true ~1.0 hedge correlation across large contango roll jumps."""
        import pandas as pd
        n = 120
        spot = 3.0 + np.cumsum(np.sin(np.linspace(0, 8.0, n)) * 0.05)
        # Contract rolls at day 60 with a +$0.80 contango jump between M1 and M2!
        syms = ["CX2301"] * 60 + ["CX2302"] * 60
        m2_syms = ["CX2302"] * 60 + ["CX2303"] * 60
        m1_px = np.where(np.arange(n) < 60, spot, spot + 0.80)
        m2_px = np.where(np.arange(n) < 60, spot + 0.80, spot + 1.40)
        df = pd.DataFrame({
            "spot_true": spot,
            "M1_price": m1_px,
            "M1_sym": syms,
            "M2_price": m2_px,
            "M2_sym": m2_syms,
        })
        eff = compute_ifrs9_hedge_effectiveness(df, horizon_days=21)
        self.assertGreater(eff["r2"], 0.999)
        self.assertAlmostEqual(eff["beta"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
