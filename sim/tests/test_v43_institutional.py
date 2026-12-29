"""Comprehensive unit & integration tests for CORTEX v4.3 bug fixes and five institutional design switches."""

from __future__ import annotations

import re
import unittest

import numpy as np

from cortex_sim.agents.oracle import ReplayOracle, RuleBasedOracle, _validate_response
from cortex_sim.agents.prompts import build_prompt_bundle
from cortex_sim.calendar import TradingCalendar
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.types import AgentRole, StrategyContext, WakeupReason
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


if __name__ == "__main__":
    unittest.main()
