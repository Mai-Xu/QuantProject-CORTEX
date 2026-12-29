"""Offline preflight audit for the v3.0 "participation ramp + masked prompt" LLM run.

Zero API calls.  The recommended formal profile is:
  - market participation 1/3 -> 1.0 linearly over the first 252 trading days
  - masked prompt (no calendar dates, contract year codes, raw headlines/details or real-world names)

It also audits the ramp/no-ramp and masked/unmasked token differences and (optionally)
replays the ramp baseline across the five robustness seeds.

Usage:
  python scripts/preflight_audit.py
  python scripts/preflight_audit.py --seed-survey
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tiktoken

from cortex_sim.agents.oracle import RuleBasedOracle
from cortex_sim.agents.prompts import PROMPT_VERSION, build_prompt_bundle
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.types import StrategyContext, StrategyDirective

DEFAULT_RAMP_DAYS = 252
DEFAULT_FLOOR = 1.0 / 3.0
BANNED_MASK_TOKENS = (
    "2023",
    "2024",
    "2025",
    "2026",
    "H100",
    "B200",
    "B300",
    "DeepSeek",
    "OpenAI",
    "GPT-",
    "CoWoS",
    "NVIDIA",
    "PJM",
    "ERCOT",
)


class _CtxCollector:
    def __init__(self) -> None:
        self.inner = RuleBasedOracle()
        self.contexts: List[StrategyContext] = []

    def decide(self, ctx: StrategyContext) -> StrategyDirective:
        self.contexts.append(ctx)
        return self.inner.decide(ctx)

    def batch_decide(self, contexts: List[StrategyContext]) -> List[StrategyDirective]:
        self.contexts.extend(contexts)
        return [self.inner.decide(ctx) for ctx in contexts]


def _pctl(values: List[int], p: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo, hi = int(pos), min(len(ordered) - 1, int(pos) + 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _describe(values: List[int]) -> Dict[str, float]:
    return {
        "total": int(sum(values)),
        "mean": round(float(statistics.mean(values)), 2),
        "min": int(min(values)),
        "p10": round(_pctl(values, 0.10), 1),
        "median": round(float(statistics.median(values)), 2),
        "p90": round(_pctl(values, 0.90), 1),
        "max": int(max(values)),
    }


def _encode_stats(contexts: List[StrategyContext], enc_name: str, mask_mode: str) -> Dict[str, Any]:
    enc = tiktoken.get_encoding(enc_name)
    s_tok: List[int] = []
    p_tok: List[int] = []
    u_tok: List[int] = []
    for ctx in contexts:
        b = build_prompt_bundle(ctx, layout="shared_day_first", mask_mode=mask_mode)
        s_tok.append(len(enc.encode(b.system)))
        p_tok.append(len(enc.encode(b.prefix_user)))
        u_tok.append(len(enc.encode(b.suffix_user)))
    total = [s + p + u for s, p, u in zip(s_tok, p_tok, u_tok)]
    return {
        "note": (
            f"{enc_name} tokenizer, measured locally on message contents ({mask_mode} prompt). "
            "Provider tokenizers and chat-template framing can differ."
        ),
        "system_tokens": _describe(s_tok),
        "daily_market_prefix_tokens": _describe(p_tok),
        "agent_dynamic_suffix_tokens": _describe(u_tok),
        "prompt_content_tokens_per_call": _describe(total),
        "prompt_content_tokens_total": int(sum(total)),
    }


def _integrity(contexts: List[StrategyContext], mask_mode: str) -> Dict[str, Any]:
    tier0 = set()
    tier1_by_day: Dict[str, str] = {}
    leak_count = 0
    for ctx in contexts:
        b = build_prompt_bundle(ctx, layout="shared_day_first", mask_mode=mask_mode)
        tier0.add(b.system)
        old = tier1_by_day.setdefault(ctx.date_str, b.prefix_user)
        assert old == b.prefix_user, f"Tier-1 changed inside {ctx.date_str}"
        shared = b.system + "\n" + b.prefix_user
        assert ctx.agent_id not in shared and ctx.agent_name not in shared
        for ev in ctx.news_inbox:
            assert str(ev["headline"]) not in shared
            assert str(ev["detail"]) not in shared
        if mask_mode == "masked":
            text = b.system + "\n" + b.full_user
            if ctx.date_str in text:
                leak_count += 1
            for item in ctx.curve:
                if str(item["symbol"]) in text:
                    leak_count += 1
            for ev in ctx.news_inbox:
                if str(ev["headline"]) in text or str(ev["detail"]) in text:
                    leak_count += 1
            if re.search(r"(?<!\d)20(?:23|24|25|26)-\d{2}-\d{2}(?!\d)", text):
                raise AssertionError(f"Masked prompt leaked an ISO date on {ctx.date_str}/{ctx.agent_id}")
            if any(year in b.system for year in ("2023", "2024", "2025", "2026")):
                raise AssertionError(f"Masked system prompt leaks a year on {ctx.date_str}/{ctx.agent_id}")
            for bad in BANNED_MASK_TOKENS[4:]:
                if bad in text:
                    raise AssertionError(f"Masked prompt leaked banned token {bad!r} on {ctx.date_str}/{ctx.agent_id}")
    assert leak_count == 0, f"masked leakage count={leak_count}"
    return {
        "mask_mode": mask_mode,
        "unique_tier0_system_prompts": len(tier0),
        "unique_tier1_prefixes": len(tier1_by_day),
        "tier0_identical_across_all_calls": len(tier0) == 1,
        "tier1_identical_across_same_day_calls": True,
        "shared_prefix_news_or_agent_leak_count": 0,
        "masked_date_contract_news_leak_count": leak_count if mask_mode == "masked" else None,
    }


def _wakeup_summary(contexts: List[StrategyContext]) -> Dict[str, Any]:
    day_counts = Counter(c.date_str for c in contexts)
    hist = Counter(day_counts.values())
    return {
        "total_calls": len(contexts),
        "unique_days": len(day_counts),
        "same_day_reuse_calls": len(contexts) - len(day_counts),
        "all_12_agent_days": sum(1 for n in day_counts.values() if n == 12),
        "calls_on_all_12_agent_days": sum(n for n in day_counts.values() if n == 12),
        "calls_per_day_histogram": {str(k): v for k, v in sorted(hist.items())},
        "by_trigger": dict(sorted(Counter(c.trigger_reason.value for c in contexts).items())),
        "by_agent": dict(sorted(Counter(c.agent_id for c in contexts).items())),
        "by_role": dict(sorted(Counter(c.role.value for c in contexts).items())),
    }


def _budget(input_tokens: int, n_calls: int, visible_mean: float) -> Dict[str, Any]:
    scenarios: Dict[str, Any] = {}
    for name, hidden_per_call in (("lean", 600), ("base", 1500), ("conservative", 3000)):
        completion = round(n_calls * (visible_mean + hidden_per_call))
        total = input_tokens + completion
        scenarios[name] = {
            "assumed_reasoning_tokens_per_call": hidden_per_call,
            "reference_visible_json_tokens_per_call": visible_mean,
            "completion_tokens": completion,
            "raw_prompt_plus_completion_tokens": total,
            "with_15pct_retry_reserve": round(total * 1.15),
        }
    return {
        "scenarios": scenarios,
        "client_cap_4096_completion_ceiling": {
            "completion_tokens": n_calls * 4096,
            "raw_prompt_plus_completion_tokens": input_tokens + n_calls * 4096,
            "note": "Assumes provider enforces 4,096 total completion tokens incl. hidden reasoning.",
        },
    }


def _hydrogen_reference() -> Dict[str, Any]:
    path = ROOT / "outputs" / "hydrogen_decisions.jsonl"
    if not path.exists():
        return {}
    enc = tiktoken.get_encoding("o200k_base")
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    toks = [
        len(enc.encode(json.dumps(row["directive"], ensure_ascii=False, separators=(",", ":"))))
        for row in raw
    ]
    return {
        "source": str(path.relative_to(ROOT)),
        "note": "Earlier 20 Hydrogen/v1 decisions; visible JSON only, no hidden reasoning tokens.",
        "n": len(toks),
        "visible_directive_tokens": _describe(toks),
    }


def _run(seed: int, participation_ramp_days: int, participation_floor: float) -> tuple[Any, _CtxCollector]:
    col = _CtxCollector()
    cfg = SimulationConfig(
        seed=seed,
        oracle=col,
        label=f"PreflightV3Seed{seed}",
        participation_floor=participation_floor,
        participation_ramp_days=participation_ramp_days,
    )
    res = SimulationEngine(cfg).run()
    return res, col


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed-survey",
        action="store_true",
        help="Rerun the ramp baseline across the 5 robustness seeds to show wakeup-count variance.",
    )
    parser.add_argument("--ramp-days", type=int, default=DEFAULT_RAMP_DAYS)
    parser.add_argument("--floor", type=float, default=DEFAULT_FLOOR)
    args = parser.parse_args()
    assert args.ramp_days > 0 and 0.0 < args.floor <= 1.0

    t0 = time.perf_counter()
    print("Collecting seed-42 v3.0 ramp / masked-profile wakeups with zero API calls...", flush=True)
    res, collector = _run(42, args.ramp_days, args.floor)
    contexts = collector.contexts
    assert res.max_abs_conservation_err == 0
    assert len(contexts) == 1204, f"Unexpected ramp baseline wakeup count: {len(contexts)}"
    assert len({c.date_str for c in contexts}) == 367

    print("Auditing v3.0 legacy no-ramp control (seed=42)...", flush=True)
    legacy_res, legacy_col = _run(42, 0, 1.0)
    assert legacy_res.max_abs_conservation_err == 0
    assert len(legacy_col.contexts) == 1155

    token_counts: Dict[str, Any] = {}
    integrity: Dict[str, Any] = {}
    for mask_mode in ("masked", "none"):
        integrity[mask_mode] = _integrity(contexts, mask_mode)
        token_counts[mask_mode] = {}
        for enc_name in ("o200k_base", "cl100k_base"):
            token_counts[mask_mode][enc_name] = _encode_stats(contexts, enc_name, mask_mode)
            print(
                f"  {mask_mode:6s} {enc_name}: "
                f"{token_counts[mask_mode][enc_name]['prompt_content_tokens_total']:,} tokens",
                flush=True,
            )

    hydrogen = _hydrogen_reference()
    visible_ref = hydrogen.get("visible_directive_tokens", {}).get("mean", 350.0)
    masked_o200 = next(
        token_counts["masked"][name]
        for name in token_counts["masked"]
        if name == "o200k_base"
    )["prompt_content_tokens_total"]
    masked_o200_stats = token_counts["masked"]["o200k_base"]["prompt_content_tokens_per_call"]

    report: Dict[str, Any] = {
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope": "Offline preflight v3.0: 1/3->1.0 participation ramp over 252 trading days + masked prompt.",
        "prompt_version": PROMPT_VERSION,
        "formal_profile": {
            "seed": 42,
            "participation_floor": args.floor,
            "participation_ramp_days": args.ramp_days,
            "mask_mode": "masked",
            "formula": "p(day) = floor + (1-floor) * min(max(day,0)/ramp_days, 1); applied to all 78 agents' risk/exposure capacity.",
        },
        "simulation": {
            "seed": 42,
            "num_days": 1044,
            "total_trades": res.total_trades,
            "conservation_err_micro": res.max_abs_conservation_err,
            "elapsed_sec": round(res.elapsed_sec, 2),
        },
        "wakeups": _wakeup_summary(contexts),
        "prompt_integrity": integrity,
        "token_counts": token_counts,
        "output_reference": hydrogen,
        "budget_scenarios_seed42_ramp_context": _budget(masked_o200, len(contexts), visible_ref),
        "budget_input_basis": {
            "masked_o200k_content_tokens": masked_o200,
            "masked_per_call": masked_o200_stats,
        },
        "legacy_no_ramp_control": {
            "wakeups": len(legacy_col.contexts),
            "wakeup_days": len({c.date_str for c in legacy_col.contexts}),
            "trades": legacy_res.total_trades,
            "conservation_err_micro": legacy_res.max_abs_conservation_err,
        },
    }

    if args.seed_survey:
        print("Seed survey (ramp enabled, same RuleBasedOracle, only for wakeup-count variance):", flush=True)
        rows = []
        for seed in (11, 22, 42, 77, 108):
            if seed == 42:
                n_calls, n_days, n_trades, err = len(contexts), len({c.date_str for c in contexts}), res.total_trades, res.max_abs_conservation_err
            else:
                sr, sc = _run(seed, args.ramp_days, args.floor)
                n_calls, n_days, n_trades, err = len(sc.contexts), len({c.date_str for c in sc.contexts}), sr.total_trades, sr.max_abs_conservation_err
            rows.append({
                "seed": seed,
                "wakeups": n_calls,
                "wakeup_days": n_days,
                "trades": n_trades,
                "conservation_err_micro": err,
            })
            print(f"  seed={seed}: wakeups={n_calls} days={n_days} err={err}", flush=True)
        report["ramp_seed_survey"] = rows

    out = ROOT / "outputs" / "preflight_audit_v3.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"PASS: {len(contexts)} wakeups / 367 days / err=0; "
        f"masked o200k input={masked_o200:,} mean={masked_o200_stats['mean']}"
    )
    print(f"Wrote {out.relative_to(ROOT)} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
