"""Regression tests for delayed disclosure, strict replay, and billing integrity."""

import json
import math
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from cortex_sim.agents.oracle import (
    OpenAICompatibleOracle, OracleUsageStats, RecordingOracle, ReplayOracle, RuleBasedOracle,
)
from cortex_sim.agents.prompts import build_llm_prompt
from cortex_sim.calendar import TradingCalendar
from cortex_sim.macro.info_bus import InfoBus
from cortex_sim.types import AgentRole, StrategyDirective, WakeupReason
from test_prompt_cache import _make_ctx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_v4_llm_simulation import may_finish


class TestPublication(unittest.TestCase):
    def test_session_visibility_and_unique_speaker_numbers(self):
        bus = InfoBus(TradingCalendar(), [], seed=5, enable_multihop=True)
        bus.register_agent("reader", AgentRole.MACRO_FUND)
        labels = []
        for i in range(13):
            s = bus.publish_cheap_talk(5, f"writer{i}", AgentRole.NEOCLOUD, "SUPPLY_OK", .6, .8, 4.0)
            labels.append(s["speaker"])
        self.assertEqual(len(set(labels)), 13)
        self.assertEqual(labels[0], "NEOCLOUD_PARTICIPANT_1")
        self.assertEqual(bus.recent_public_statements, [])
        self.assertEqual(bus.deliver_day(5), {})
        self.assertEqual(len(bus.deliver_day(6)["reader"]), 13)
        self.assertEqual([s["speaker"] for s in bus.recent_public_statements], labels)
        again = bus.publish_cheap_talk(6, "writer0", AgentRole.NEOCLOUD, "SUPPLY_OK", .6, .8, 4.0)
        self.assertEqual(again["speaker"], labels[0])
        self.assertTrue(all(s["session"] <= 6 for s in bus.recent_public_statements))

    def test_end_of_simulation_does_not_score_a_15day_forecast_after_one_day(self):
        bus = InfoBus(TradingCalendar(), [], seed=5, enable_multihop=True)
        last = bus.calendar.num_days - 1
        speaker = type("Agent", (), {"public_credibility": 0.8})()
        bus.publish_cheap_talk(last - 1, "N", AgentRole.NEOCLOUD, "SUPPLY_TIGHT", .8, .8, 4.0)
        bus.evaluate_cheap_talk_reputation(last, 2.0, {"N": speaker})
        self.assertEqual(speaker.public_credibility, 0.8)


class TestReplay(unittest.TestCase):
    def test_two_same_day_decisions_and_margin_buffer_survive_a_roundtrip(self):
        a = _make_ctx()
        b = replace(a, trigger_reason=WakeupReason.MARGIN_WARNING)
        recorder = RecordingOracle(RuleBasedOracle(), layout="agent_first",
                                   rationale_lang="zh", mask_mode="masked_v4")
        first = StrategyDirective(.24, {"M1": 1.0}, margin_buffer_ratio=.73)
        second = StrategyDirective(.68, {"Q1": 1.0}, margin_buffer_ratio=.26)
        recorder._record(a, first)
        recorder._record(b, second)
        self.assertEqual(recorder.records[0]["prompt"], build_llm_prompt(a, "agent_first", "zh", "masked_v4"))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "decisions.json"
            p.write_text(json.dumps(recorder.records), encoding="utf-8")
            replay = ReplayOracle(p, strict=True)
            self.assertEqual(replay.decide(a).margin_buffer_ratio, .73)
            self.assertEqual(replay.decide(b).target_ratio, .68)
            replay.assert_complete()
            self.assertEqual(replay.hits, 2)
            with self.assertRaisesRegex(ValueError, "No matching"):
                replay.decide(b)

    def test_context_drift_and_unused_decisions_fail_strict_replay(self):
        ctx = _make_ctx()
        rec = RecordingOracle(RuleBasedOracle(), mask_mode="masked")
        rec.decide(ctx)
        strict = ReplayOracle(decisions_list=rec.records, strict=True)
        with self.assertRaisesRegex(ValueError, "context changed"):
            strict.decide(replace(ctx, spot_index=9.99))
        with self.assertRaisesRegex(ValueError, "unused"):
            strict.assert_complete()
        with self.assertRaisesRegex(ValueError, "complete v4.2"):
            ReplayOracle(decisions_list=[{**rec.records[0], "prompt_sha256": ""}], strict=True)

    def test_nested_legacy_jsonl_is_accepted_but_never_reused(self):
        ctx = _make_ctx()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "legacy.jsonl"
            p.write_text(json.dumps({"date": ctx.date_str, "agent_id": ctx.agent_id,
                                     "directive": {"target_ratio": .5, "tenor_weights": {"Q1": 1.0}}}) + "\n",
                         encoding="utf-8")
            r = ReplayOracle(p)
            self.assertEqual(r.decide(ctx).source, "hydrogen")
            self.assertEqual(r.decide(ctx).source, "rule")
            self.assertEqual((r.hits, r.misses), (1, 1))

    def test_strict_replay_rejects_invalid_directive_or_wrong_trigger_before_consumption(self):
        ctx = _make_ctx()
        recorder = RecordingOracle(RuleBasedOracle(), mask_mode="masked")
        recorder.decide(ctx)
        entry = recorder.records[0]
        with self.assertRaisesRegex(ValueError, "Missing trigger"):
            ReplayOracle(decisions_list=[{**entry, "trigger": ""}], strict=True)
        with self.assertRaisesRegex(ValueError, "one object"):
            ReplayOracle(decisions_list=[None], strict=True)
        for change in ({"target_ratio": float("nan")}, {"day_idx": ctx.day_idx + 1}):
            replay = ReplayOracle(decisions_list=[{**entry, **change}], strict=True)
            with self.assertRaises(ValueError):
                replay.decide(ctx)
            self.assertEqual((replay.hits, replay.unused), (0, 1))

    def test_bad_batch_length_fails_before_records_are_written(self):
        class EmptyBatch:
            def batch_decide(self, items):
                return []
        rec = RecordingOracle(EmptyBatch())
        with self.assertRaises(ValueError):
            rec.batch_decide([_make_ctx(), _make_ctx()])
        self.assertEqual(rec.records, [])

    def test_fallback_switch_never_disables_ledger_checks(self):
        self.assertFalse(may_finish({"conservation": False}, 0, True))
        self.assertFalse(may_finish({"liquidations": False}, 2, True))
        self.assertFalse(may_finish({"ledger": True}, 1, False))
        self.assertTrue(may_finish({"ledger": True}, 1, True))


class TestOfflineCache(unittest.TestCase):
    def test_invalid_json_shapes_cannot_count_as_successful_model_decisions(self):
        ctx = _make_ctx()
        valid = asdict(RuleBasedOracle().decide(ctx))
        malformed = [{}, {"target_ratio": .6}, {**valid, "target_ratio": float("nan")},
                     {**valid, "tenor_weights": {"M1": 1}}, {**valid, "confidence": "bad"},
                     {**valid, "execution_urgency": "MAYBE"}]
        for payload in malformed:
            with self.subTest(keys=payload.keys()):
                o = OpenAICompatibleOracle(model="mock", max_retries=0, api_key="dummy")
                with patch.object(o, "_invoke_api", return_value=(json.dumps(payload), None, None)):
                    self.assertEqual(o.decide(ctx).source, "rule_fallback")
                self.assertEqual((o.stats.api_calls, o.stats.invalid_responses, o.stats.fallbacks), (1, 1, 1))
                self.assertEqual(o._cache, {})

    def test_cache_only_mode_never_tries_network_or_falls_back(self):
        o = OpenAICompatibleOracle(cache_only=True, max_concurrency=2, prime_first=False)
        with patch.object(o, "_invoke_api", side_effect=AssertionError("network")) as call:
            with self.assertRaisesRegex(RuntimeError, "Cache miss"):
                o.batch_decide([_make_ctx("A"), _make_ctx("B")])
            call.assert_not_called()
        self.assertEqual((o.stats.api_calls, o.stats.fallbacks), (0, 0))

    def test_interrupted_multibyte_cache_tail_and_repeat_hits(self):
        ctx = _make_ctx()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cache.jsonl"
            p.write_bytes(b'{"interrupted":"\xe4\xb8')
            o = OpenAICompatibleOracle(cache_path=p, model="mock", max_retries=0, api_key="dummy")
            answer = json.dumps(asdict(RuleBasedOracle().decide(ctx)))
            usage = {"prompt_tokens": 107, "completion_tokens": 31}
            with patch.object(o, "_invoke_api", return_value=(answer, "not-for-disk", usage)):
                self.assertEqual(o.decide(ctx).source, "llm")
            self.assertNotIn(b"not-for-disk", p.read_bytes())
            r = OpenAICompatibleOracle(cache_path=p, model="mock", cache_only=True)
            r.decide(ctx)
            r.batch_decide([ctx, ctx])
            self.assertEqual(r.stats.local_disk_cache_hits, 3)
            self.assertEqual((r.stats.replayed_cache_calls, r.stats.api_calls), (1, 0))
            self.assertEqual((r.stats.prompt_tokens, r.stats.completion_tokens), (107, 31))

    def test_native_cache_cost_includes_small_cached_prefix(self):
        stats = OracleUsageStats()
        stats.record_usage({"input_tokens": 2000, "cache_read_input_tokens": 300,
                            "cache_creation_input_tokens": 100})
        self.assertEqual(stats.prompt_tokens, 2400)
        self.assertEqual(stats.uncached_input_tokens, 2000)

    def test_invalid_cached_answer_never_succeeds_or_makes_a_network_request(self):
        ctx = _make_ctx()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cache.jsonl"
            writer = OpenAICompatibleOracle(model="mock", api_key="dummy", cache_path=p)
            raw = json.dumps(asdict(RuleBasedOracle().decide(ctx)))
            with patch.object(writer, "_invoke_api", return_value=(raw, None, None)):
                writer.decide(ctx)
            item = json.loads(p.read_text(encoding="utf-8"))
            item["directive"]["confidence"] = "missing"
            p.write_text(json.dumps(item), encoding="utf-8")
            reader = OpenAICompatibleOracle(model="mock", cache_path=p, cache_only=True)
            with patch.object(reader, "_invoke_api", side_effect=AssertionError("network")) as call:
                for func in (lambda: reader.decide(ctx), lambda: reader.batch_decide([ctx])):
                    with self.assertRaisesRegex(RuntimeError, "Invalid cached decision"):
                        func()
                call.assert_not_called()
            self.assertEqual((reader.stats.local_disk_cache_hits, reader.stats.fallbacks), (0, 0))

    def test_checkpoint_write_error_cannot_produce_a_hidden_fallback(self):
        ctx = _make_ctx()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cache.jsonl"
            o = OpenAICompatibleOracle(model="mock", api_key="dummy", cache_path=p)
            p.mkdir()  # A directory cannot be opened as a writable JSONL file.
            raw = json.dumps(asdict(RuleBasedOracle().decide(ctx)))
            with patch.object(o, "_invoke_api", return_value=(raw, None, None)) as call:
                with self.assertRaisesRegex(RuntimeError, "Cannot save decision"):
                    o.decide(ctx)
                call.assert_called_once()
            self.assertFalse(o._cache)
            self.assertEqual((o.stats.invalid_responses, o.stats.fallbacks), (0, 0))

    def test_sanitizer_never_turns_nonfinite_values_into_maximum_leverage(self):
        d = StrategyDirective(float("nan"), {"M2": float("inf"), "Q1": 1.0},
                              confidence=float("inf"), spread_targets={"M1-M2": float("inf")}).sanitized(False)
        self.assertEqual(d.target_ratio, 0.0)
        self.assertEqual(d.confidence, .6)
        self.assertEqual(d.spread_targets, {})
        self.assertTrue(all(math.isfinite(v) for v in d.tenor_weights.values()))
        self.assertAlmostEqual(sum(d.tenor_weights.values()), 1.0)
