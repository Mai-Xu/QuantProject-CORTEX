import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from cortex_sim.agents.oracle import OpenAICompatibleOracle, OracleUsageStats
from cortex_sim.agents.prompts import (
    GLOBAL_SYSTEM_PROMPT,
    MASKED_GLOBAL_SYSTEM_PROMPT,
    build_llm_messages,
    build_prompt_bundle,
    extract_json_object,
    get_system_prompt,
)
from cortex_sim.types import AgentRole, StrategyContext, StrategyDirective, WakeupReason


def _make_ctx(
    agent_id: str = "NC_LEV_HIGH",
    name: str = "HyperScale-X",
    role: AgentRole = AgentRole.NEOCLOUD,
    date_str: str = "2025-12-22",
    util: float | None = 0.924,
    crunch: float | None = None,
    headline: str = "SECRET_PRIVATE_HEADLINE_XYZ",
    op_cash: float = 14_660_123.0,
) -> StrategyContext:
    return StrategyContext(
        agent_id=agent_id,
        agent_name=name,
        role=role,
        persona=f"Mandate for {name}",
        day_idx=775,
        date_str=date_str,
        trigger_reason=WakeupReason.MAJOR_NEWS,
        portfolio={
            "equity_usd": 1_950_000.0,
            "wallet_usd": 1_900_000.0,
            "im_usd": 1_720_000.0,
            "mm_usd": 917_000.0,
            "im_buffer_usd": 230_000.0,
            "mm_buffer_usd": 1_033_000.0,
            "margin_util": 0.882,
            "mm_buffer": 0.530,
            "drawdown": -0.536,
            "net_contracts": -2400,
            "gross_contracts": 2400,
            "est_1pct_move_pnl_usd": -115_200.0,
            "im_per_contract_usd": 705.0,
        },
        positions_by_slot={"M1": -300, "M2": -600, "Q1": -800, "Q2": -500, "Q3": -200},
        physical_state={
            "operating_cash_usd": op_cash,
            "credit_available_usd": 1_900_000.0,
            "credit_drawn_usd": 0.0,
            "debt_principal_usd": 115_000_000.0,
            "monthly_gpu_contracts": 1550.0,
            "margin_call_days": 16,
            "distressed": 0.0,
        },
        curve=[
            {"slot": "M1", "symbol": "CX2601", "dte": 19, "mark_usd": 4.70, "spread_usd": 0.12, "basis_vs_spot": 0.343, "oi": 1800, "vol": 1311},
            {"slot": "M2", "symbol": "CX2602", "dte": 44, "mark_usd": 4.70, "spread_usd": 0.12, "basis_vs_spot": 0.343, "oi": 1600, "vol": 620},
            {"slot": "Q1", "symbol": "CX2603", "dte": 64, "mark_usd": 4.85, "spread_usd": 0.10, "basis_vs_spot": 0.493, "oi": 2330, "vol": 510},
            {"slot": "Q2", "symbol": "CX2606", "dte": 129, "mark_usd": 4.91, "spread_usd": 0.12, "basis_vs_spot": 0.553, "oi": 1400, "vol": 300},
            {"slot": "Q3", "symbol": "CX2609", "dte": 194, "mark_usd": 4.95, "spread_usd": 0.15, "basis_vs_spot": 0.593, "oi": 900, "vol": 180},
        ],
        spot_index=4.357,
        spot_ret_5d=0.112,
        spot_ret_20d=0.299,
        spot_ret_60d=0.9937,
        realized_vol_20d=0.4783,
        fed_rate_public=0.0408,
        retail_sentiment=0.72,
        private_utilization_est=util,
        crunch_spread_usd=crunch,
        news_inbox=[{
            "date": date_str,
            "category": "GPU_SUPPLY",
            "headline": headline,
            "detail": "Private detail SECRET_DETAIL_999",
            "severity": 0.87,
            "direction_hint": 0.82,
            "horizon_days": 15,
            "early_signal": True,
            "deltas": {"demand": 0.10},
        }],
        recent_memory=[{"date": "2025-12-01", "trigger": "MONTHLY_REVIEW", "target_ratio": 0.709, "risk_mode": "OPPORTUNISTIC", "rationale": "Locked contango"}],
        exposure_spec={"prev_target_ratio": 0.709, "reserved_share": 0.15, "exposed_fwd_contracts": 3952.5, "cur_eff_ratio": 0.607},
    )


class TestPromptCache(unittest.TestCase):
    def test_tier0_and_tier1_byte_identity_and_zero_leakage(self):
        c_nc = _make_ctx("NC_LEV_HIGH", "HyperScale-X", AgentRole.NEOCLOUD, util=0.924, headline="SECRET_NC_NEWS", op_cash=14_660_123.0)
        c_lab = _make_ctx("LAB_FRONTIER", "ApexAI", AgentRole.AI_LAB, util=None, crunch=-1.114, headline="SECRET_LAB_NEWS", op_cash=99_887_766.0)
        b_nc = build_prompt_bundle(c_nc, layout="shared_day_first")
        b_lab = build_prompt_bundle(c_lab, layout="shared_day_first")

        # Tier 0 and Tier 1 MUST be strictly byte-identical across different agents on the same day
        self.assertEqual(b_nc.system, b_lab.system)
        self.assertEqual(b_nc.prefix_user, b_lab.prefix_user)
        # Tier 2 MUST differ
        self.assertNotEqual(b_nc.suffix_user, b_lab.suffix_user)
        # Zero leakage of private data or news into Tier 0 or Tier 1
        shared = b_nc.system + "\n" + b_nc.prefix_user
        for secret in ("SECRET_NC_NEWS", "SECRET_LAB_NEWS", "SECRET_DETAIL_999", "0.924", "-1.114", "14660123", "99887766", "HyperScale-X", "ApexAI"):
            self.assertNotIn(secret, shared)

        # zh rationale mode keeps exact English system prompt as prefix
        b_zh = build_prompt_bundle(c_nc, rationale_lang="zh")
        self.assertTrue(b_zh.system.startswith(GLOBAL_SYSTEM_PROMPT))

    def test_masked_prompt_hides_calendar_codes_and_raw_headlines(self):
        ctx = _make_ctx(date_str="2025-12-22")
        ctx.market_participation = 0.5
        ctx.market_participation_floor = 1.0 / 3.0
        ctx.market_participation_ramp_days = 252
        ctx.persona = "Mandate mentions CoWoS packaging and H100 capacity."
        b = build_prompt_bundle(ctx, mask_mode="masked")
        text = b.system + "\n" + b.full_user

        for secret in (
            "2025-12-22",
            "CX2601",
            "SECRET_PRIVATE_HEADLINE_XYZ",
            "SECRET_DETAIL_999",
            "CoWoS",
            "H100",
            "2023-2026",
            "B300",
        ):
            self.assertNotIn(secret, text)
        self.assertIn("session=775", b.prefix_user)
        self.assertNotIn("fed=", b.prefix_user)
        self.assertIn("cb_rate=", b.prefix_user)
        self.assertIn('"mkt":{"p":0.5', b.suffix_user)
        self.assertIn('"ago":21', b.suffix_user)
        self.assertIn('"cat":"GPU_SUPPLY"', b.suffix_user)
        self.assertEqual(b.mask_mode, "masked")
        self.assertIn("Anonymized Market Protocol", b.system)
        self.assertNotIn("2023-2026", get_system_prompt(mask_mode="masked"))
        self.assertIn("2023-2026", get_system_prompt(mask_mode="none"))
        self.assertNotEqual(MASKED_GLOBAL_SYSTEM_PROMPT, GLOBAL_SYSTEM_PROMPT)

    def test_masked_mode_is_separate_cache_key(self):
        ctx = _make_ctx()
        normal = OpenAICompatibleOracle(model="mock", api_key="dummy", cache_path=None, mask_mode="none")
        masked = OpenAICompatibleOracle(model="mock", api_key="dummy", cache_path=None, mask_mode="masked")
        self.assertEqual(normal.mask_mode, "none")
        self.assertEqual(masked.mask_mode, "masked")
        self.assertNotEqual(
            normal._cache_key(build_prompt_bundle(ctx, mask_mode="none")),
            masked._cache_key(build_prompt_bundle(ctx, mask_mode="masked")),
        )

    def test_anthropic_cache_control_breakpoints(self):
        ctx = _make_ctx()
        msgs_bp = build_llm_messages(ctx, cache_mode="anthropic", place_prefix_breakpoint=True)
        self.assertEqual(msgs_bp[0]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(msgs_bp[1]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertNotIn("cache_control", msgs_bp[1]["content"][1])

        # Single-agent day skips Tier-1 write breakpoint
        msgs_no = build_llm_messages(ctx, cache_mode="anthropic", place_prefix_breakpoint=False)
        self.assertEqual(msgs_no[0]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertNotIn("cache_control", msgs_no[1]["content"][0])

    def test_system_prompt_clears_universal_cache_threshold(self):
        import tiktoken
        for enc_name in ("o200k_base", "cl100k_base"):
            enc = tiktoken.get_encoding(enc_name)
            n_tok = len(enc.encode(GLOBAL_SYSTEM_PROMPT))
            # Must clear 2,048-token threshold (Gemini Pro / Claude Haiku) with headroom, without bloat
            self.assertGreaterEqual(n_tok, 2150, f"{enc_name}: {n_tok} < 2150")
            self.assertLessEqual(n_tok, 2700, f"{enc_name}: {n_tok} too long")

    def test_extract_json_object_variants(self):
        raw = '{"target_ratio":0.5,"rationale":"ok {nested}"}'
        self.assertEqual(extract_json_object(raw)["target_ratio"], 0.5)
        with_think = f"<think>Let me compute {{a: 1}}...</think>\n```json\n{raw}\n```\nDone."
        self.assertEqual(extract_json_object(with_think)["rationale"], "ok {nested}")
        with_prose = f"Here is my answer:\n{raw}\nThanks!"
        self.assertEqual(extract_json_object(with_prose)["target_ratio"], 0.5)
        with self.assertRaises(ValueError):
            extract_json_object("<think>only thinking</think>")

    def test_usage_stats_across_providers(self):
        st = OracleUsageStats()
        # OpenAI / Gemini / Qwen / vLLM style
        st.record_usage({"prompt_tokens": 1800, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 1400}, "completion_tokens_details": {"reasoning_tokens": 120}})
        # DeepSeek style
        st.record_usage({"prompt_tokens": 1800, "completion_tokens": 180, "prompt_cache_hit_tokens": 1500, "prompt_cache_miss_tokens": 300})
        # Anthropic style (input_tokens excludes cache read/write)
        st.record_usage({"input_tokens": 300, "cache_read_input_tokens": 1300, "cache_creation_input_tokens": 200, "output_tokens": 150})
        self.assertEqual(st.prompt_tokens, 5400)
        self.assertEqual(st.cached_tokens, 4200)
        self.assertEqual(st.cache_write_tokens, 200)
        self.assertEqual(st.completion_tokens, 530)
        self.assertEqual(st.reasoning_tokens, 120)
        self.assertAlmostEqual(st.provider_cache_hit_rate, 4200 / 5400, places=5)
        self.assertGreater(st.estimated_savings_usd, 0.0)

    def test_invalid_response_still_counts_billed_usage(self):
        class BadJsonOracle(OpenAICompatibleOracle):
            def _invoke_api(self, messages):
                usage = SimpleNamespace(prompt_tokens=1200, completion_tokens=900)
                return "truncated, not json", None, usage

        oracle = BadJsonOracle(model="mock", api_key="dummy", cache_path=None, max_retries=0)
        directive = oracle.decide(_make_ctx())
        self.assertEqual(directive.source, "rule_fallback")
        stats = oracle.stats.summary()
        self.assertEqual(stats["api_calls"], 1)
        self.assertEqual(stats["invalid_responses"], 1)
        self.assertEqual(stats["fallbacks"], 1)
        self.assertEqual(stats["prompt_tokens"], 1200)
        self.assertEqual(stats["completion_tokens"], 900)

    def test_malformed_response_is_retried_before_fallback(self):
        valid = json.dumps({
            "target_ratio": 0.45,
            "tenor_weights": {"M1": 0.1, "M2": 0.25, "Q1": 0.35, "Q2": 0.2, "Q3": 0.1},
            "curve_slope_bet": 0.0,
            "execution_urgency": "NORMAL",
            "risk_mode": "NEUTRAL",
            "margin_buffer_ratio": 0.4,
            "capex_adjustment": 0.0,
            "confidence": 0.7,
            "rationale": "Retry recovered a valid directive.",
        })

        class FlakyJsonOracle(OpenAICompatibleOracle):
            calls = 0

            def _invoke_api(self, messages):
                FlakyJsonOracle.calls += 1
                usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=200)
                if FlakyJsonOracle.calls == 1:
                    return "I forgot to close the JSON: {", None, usage
                return valid, "brief reasoning", usage

        oracle = FlakyJsonOracle(model="mock", api_key="dummy", cache_path=None, max_retries=2)
        directive = oracle.decide(_make_ctx())
        self.assertEqual(directive.source, "llm")
        self.assertEqual(oracle.stats.api_calls, 2)
        self.assertEqual(oracle.stats.invalid_responses, 1)
        self.assertEqual(oracle.stats.fallbacks, 0)
        self.assertEqual(oracle.stats.prompt_tokens, 2000)
        self.assertEqual(oracle.stats.completion_tokens, 400)

    def test_sanitizer_honours_prompt_margin_buffer_bounds(self):
        low = StrategyDirective(target_ratio=0.5, tenor_weights={}, margin_buffer_ratio=0.0).sanitized(True)
        high = StrategyDirective(target_ratio=0.5, tenor_weights={}, margin_buffer_ratio=9.0).sanitized(True)
        self.assertEqual(low.margin_buffer_ratio, 0.15)
        self.assertEqual(high.margin_buffer_ratio, 1.20)

    def test_batch_decide_prime_then_fan_out_and_disk_cache(self):
        valid_json = json.dumps({
            "target_ratio": 0.45,
            "tenor_weights": {"M1": 0.1, "M2": 0.25, "Q1": 0.35, "Q2": 0.2, "Q3": 0.1},
            "curve_slope_bet": 0.0,
            "execution_urgency": "NORMAL",
            "risk_mode": "DEFENSIVE",
            "margin_buffer_ratio": 0.45,
            "capex_adjustment": -0.1,
            "confidence": 0.75,
            "rationale": "Test decision.",
        })
        events = []
        ev_lock = threading.Lock()

        class FakeOracle(OpenAICompatibleOracle):
            def _invoke_api(self, messages):
                user_txt = messages[1]["content"]
                tag = user_txt.split("id=")[1].split(" ")[0]
                with ev_lock:
                    events.append(("start", tag, time.monotonic()))
                time.sleep(0.05)
                with ev_lock:
                    events.append(("end", tag, time.monotonic()))
                usage = SimpleNamespace(prompt_tokens=1600, completion_tokens=100, prompt_cache_hit_tokens=1200)
                return valid_json, "brief chain of thought", usage

        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "cache.jsonl"
            oracle = FakeOracle(model="deepseek-reasoner", api_key="dummy", cache_path=cpath, max_concurrency=4)
            # Reasoning model auto-omits temperature
            self.assertIsNone(oracle.temperature)
            ctxs = [_make_ctx(f"AG_{i}", f"Agent{i}") for i in range(4)]
            out1 = oracle.batch_decide(ctxs)
            self.assertEqual(len(out1), 4)
            self.assertEqual(oracle.stats.api_calls, 4)
            self.assertEqual(oracle.stats.local_disk_cache_hits, 0)

            # Verify AG_0 finished BEFORE AG_1/2/3 started (cache priming!)
            end_0 = next(t for kind, tag, t in events if kind == "end" and tag == "AG_0")
            starts_tail = [t for kind, tag, t in events if kind == "start" and tag != "AG_0"]
            self.assertTrue(all(st >= end_0 - 1e-6 for st in starts_tail), f"Stampede detected: {events}")

            # A same-process cache hit must not double-count the already recorded original call.
            oracle.batch_decide(ctxs)
            self.assertEqual(oracle.stats.api_calls, 4)
            self.assertEqual(oracle.stats.local_disk_cache_hits, 4)
            self.assertEqual(oracle.stats.prompt_tokens, 4 * 1600)

            # Second run hits local disk cache with 0 API calls
            oracle2 = FakeOracle(model="deepseek-reasoner", api_key="dummy", cache_path=cpath, max_concurrency=4)
            out2 = oracle2.batch_decide(ctxs)
            self.assertEqual(oracle2.stats.api_calls, 0)
            self.assertEqual(oracle2.stats.local_disk_cache_hits, 4)
            self.assertEqual(out2[0].source, "llm_cache")
            # Resume must report the original API usage, not just the last process's calls.
            self.assertEqual(oracle2.stats.replayed_cache_calls, 4)
            self.assertEqual(oracle2.stats.prompt_tokens, 4 * 1600)
            self.assertEqual(oracle2.stats.completion_tokens, 4 * 100)


if __name__ == "__main__":
    unittest.main()
