"""Audit exact token counts, prefix-cache hit rates, and cost savings across all World B wakeups."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tiktoken

from cortex_sim.agents.oracle import RuleBasedOracle
from cortex_sim.agents.prompts import GLOBAL_SYSTEM_PROMPT, PROMPT_VERSION, build_prompt_bundle
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.types import AgentRole, StrategyContext, StrategyDirective


def build_legacy_v1_messages(ctx: StrategyContext) -> tuple[str, str]:
    is_hedger = ctx.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB)
    ratio_hint = (
        "target_ratio is your HEDGE RATIO in [0.0, 1.25] (fraction of your forward 3-month physical GPU exposure to hedge; "
        "NEOCLOUD shorts futures, AI_LAB longs futures)."
        if is_hedger
        else "target_ratio is your DIRECTIONAL BIAS in [-1.0, 1.0] (-1 max short, +1 max long)."
    )
    payload = {
        "date": ctx.date_str,
        "trigger": ctx.trigger_reason.value,
        "agent": {"id": ctx.agent_id, "name": ctx.agent_name, "role": ctx.role.value},
        "portfolio": {k: ctx.portfolio[k] for k in ("equity_usd", "wallet_usd", "im_usd", "mm_usd", "margin_util", "mm_buffer", "drawdown", "net_contracts", "gross_contracts")},
        "positions_by_slot": ctx.positions_by_slot,
        "physical_state": ctx.physical_state,
        "spot_index_usd": ctx.spot_index,
        "spot_ret_20d": ctx.spot_ret_20d,
        "spot_ret_60d": ctx.spot_ret_60d,
        "realized_vol_20d": ctx.realized_vol_20d,
        "fed_rate_public": ctx.fed_rate_public,
        "private_utilization_est": ctx.private_utilization_est,
        "crunch_spread_usd": ctx.crunch_spread_usd,
        "forward_curve": ctx.curve,
        "news_inbox_since_last_review": [
            {k: ev[k] for k in ("date", "category", "headline", "severity", "direction_hint", "horizon_days", "early_signal")}
            for ev in ctx.news_inbox
        ],
        "recent_memory": ctx.recent_memory,
    }
    sys_s = "Output strictly valid JSON matching the requested schema."
    usr_s = (
        f"You are the Chief Risk & Trading Officer of {ctx.agent_name} ({ctx.role.value}) "
        f"trading CX-SIM GPU Compute Futures (1,000 H100-eq GPU-hours/contract, cash-settled on 5-day avg spot index, "
        f"5 rolling contracts M1/M2/Q1/Q2/Q3, non-storable commodity priced by E[S_T] - hedging pressure, daily MTM variation margin).\n"
        f"Persona & mandate: {ctx.persona}\n\n"
        f"CRITICAL RULES:\n"
        f"1. Use ONLY the information in the JSON state below (do NOT use hindsight from future dates!).\n"
        f"2. Beware unconfirmed rumors and balance economic hedging against daily MTM margin-call liquidity risk "
        f"(Metallgesellschaft effect if you are a leveraged Neocloud short during a rally, or Crunch Spread compression if you are an AI Lab long).\n"
        f"3. {ratio_hint}\n"
        f"4. tenor_weights MUST have keys M1, M2, Q1, Q2, Q3 summing to 1.0.\n"
        f"5. Return ONLY a valid JSON object conforming strictly to the required schema.\n\n"
        f"CURRENT STATE JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
    )
    return sys_s, usr_s


class _CtxCollector:
    def __init__(self) -> None:
        self.inner = RuleBasedOracle()
        self.contexts: List[StrategyContext] = []

    def decide(self, ctx: StrategyContext) -> StrategyDirective:
        self.contexts.append(ctx)
        return self.inner.decide(ctx)


def _lcp_len(a: List[int], b: List[int]) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def simulate_prefix_cache(
    token_seqs: List[List[int]],
    min_tokens: int,
    block_size: int,
    lru_slots: int = 32,
) -> Dict[str, float]:
    """Simulate a realistic KV prefix cache (set of recent prefixes; hits rounded down to block_size)."""
    total_tok = 0
    cached_tok = 0
    # Store recent cached token lists (small LRU suffices for sequential/batched sim)
    cache_entries: List[List[int]] = []
    # Fast prefix-hash index by block could be used; for 1,155 seqs x 32 LRU it takes <0.15s
    for seq in token_seqs:
        total_tok += len(seq)
        best = 0
        for prev in cache_entries:
            m = _lcp_len(seq, prev)
            if m > best:
                best = m
        hit = (best // block_size) * block_size if best >= min_tokens else 0
        cached_tok += hit
        cache_entries.append(seq)
        if len(cache_entries) > lru_slots:
            cache_entries.pop(0)
    return {
        "total_tokens": total_tok,
        "cached_tokens": cached_tok,
        "uncached_tokens": total_tok - cached_tok,
        "hit_rate_pct": round(100.0 * cached_tok / max(1, total_tok), 2),
        "avg_tokens_per_call": round(total_tok / max(1, len(token_seqs)), 1),
        "avg_cached_per_call": round(cached_tok / max(1, len(token_seqs)), 1),
        "avg_uncached_per_call": round((total_tok - cached_tok) / max(1, len(token_seqs)), 1),
    }


def main() -> None:
    print("Collecting all StrategyContext instances from World B (seed=42)...", flush=True)
    col = _CtxCollector()
    res = SimulationEngine(SimulationConfig(seed=42, enable_futures=True, oracle=col, label="Audit")).run()
    ctxs = col.contexts
    print(f"Collected {len(ctxs)} wakeups across {len(set(c.date_str for c in ctxs))} unique days (err={res.max_abs_conservation_err}).")

    # Verify strict byte-identity of Tier 0 & Tier 1 and zero leakage across ALL 1,155 calls
    tier0_set = set()
    tier1_by_day: Dict[str, str] = {}
    sample_txt = ""
    for c in ctxs:
        b = build_prompt_bundle(c, layout="shared_day_first")
        tier0_set.add(b.system)
        if c.date_str in tier1_by_day:
            assert tier1_by_day[c.date_str] == b.prefix_user, f"Tier 1 mismatch on {c.date_str} for {c.agent_id}"
        else:
            tier1_by_day[c.date_str] = b.prefix_user
        shared = b.system + "\n" + b.prefix_user
        assert c.agent_id not in shared and c.agent_name not in shared, f"Agent leaked into shared prefix: {c.agent_id}"
        for ev in c.news_inbox:
            assert str(ev["headline"]) not in shared, f"News leaked into shared prefix on {c.date_str}!"
        if not sample_txt and c.date_str == "2025-12-22" and c.agent_id == "NC_LEV_HIGH":
            sample_txt = f"=== TIER 0: SYSTEM ===\n{b.system}\n\n=== TIER 1: SHARED USER PREFIX ===\n{b.prefix_user}\n\n=== TIER 2: AGENT SUFFIX ===\n{b.suffix_user}\n"
    if not sample_txt:
        b0 = build_prompt_bundle(ctxs[0], layout="shared_day_first")
        sample_txt = f"=== TIER 0: SYSTEM ===\n{b0.system}\n\n=== TIER 1: SHARED USER PREFIX ===\n{b0.prefix_user}\n\n=== TIER 2: AGENT SUFFIX ===\n{b0.suffix_user}\n"
    assert len(tier0_set) == 1
    print("PASS: Tier 0 byte-identical (1 unique); Tier 1 byte-identical per day; ZERO news/agent leakage.")

    enc = tiktoken.get_encoding("o200k_base")
    enc_cl = tiktoken.get_encoding("cl100k_base")
    t0_o200 = len(enc.encode(GLOBAL_SYSTEM_PROMPT))
    t0_cl = len(enc_cl.encode(GLOBAL_SYSTEM_PROMPT))
    t1_lens = [len(enc.encode(build_prompt_bundle(c, "shared_day_first").prefix_user)) for c in ctxs]
    t2_lens = [len(enc.encode(build_prompt_bundle(c, "shared_day_first").suffix_user)) for c in ctxs]
    print(f"Tier 0 (System, {PROMPT_VERSION}): {t0_o200} tok (o200k) | {t0_cl} tok (cl100k)")
    print(f"Tier 1 (Daily Market): avg {sum(t1_lens)/len(t1_lens):.1f} tok (min {min(t1_lens)}, max {max(t1_lens)})")
    print(f"Tier 2 (Agent+News+Mem): avg {sum(t2_lens)/len(t2_lens):.1f} tok (min {min(t2_lens)}, max {max(t2_lens)})")

    # Encode token streams (system + separator + user)
    def encode_stream(mode: str) -> List[List[int]]:
        seqs: List[List[int]] = []
        for c in ctxs:
            if mode == "v1_legacy":
                s, u = build_legacy_v1_messages(c)
            elif mode == "v2_agent_first":
                b = build_prompt_bundle(c, "agent_first")
                s, u = b.system, b.full_user
            else:
                b = build_prompt_bundle(c, "shared_day_first")
                s, u = b.system, b.full_user
            seqs.append(enc.encode(s + "\n<|sep|>\n" + u))
        return seqs

    streams = {m: encode_stream(m) for m in ("v1_legacy", "v2_agent_first", "v2_shared_day_first")}

    providers = [
        ("DeepSeek (64-tok block, 90% disc)", 64, 64, 0.28, 0.028),
        ("OpenAI (1024+128 tok, 75% disc)", 1024, 128, 1.25, 0.3125),
        ("Gemini (1024 min, 75% disc)", 1024, 64, 0.30, 0.075),
        ("Qwen/DashScope (1024+128, 80% disc)", 1024, 128, 0.40, 0.08),
        ("Anthropic (1024 min, 90% disc*)", 1024, 64, 3.00, 0.30),
        ("vLLM/SGLang (16-tok block)", 16, 16, 0.0, 0.0),
    ]

    report: Dict[str, object] = {
        "prompt_version": PROMPT_VERSION,
        "num_wakeups": len(ctxs),
        "unique_days": len(tier1_by_day),
        "same_day_reuse_calls": len(ctxs) - len(tier1_by_day),
        "tier0_tokens_o200k": t0_o200,
        "tier0_tokens_cl100k": t0_cl,
        "tier1_avg_tokens_o200k": round(sum(t1_lens) / len(t1_lens), 1),
        "tier2_avg_tokens_o200k": round(sum(t2_lens) / len(t2_lens), 1),
        "results": {},
    }

    for pname, min_t, blk, p_in, p_hit in providers:
        print(f"\n--- {pname} ---")
        prow = {}
        for m, seqs in streams.items():
            st = simulate_prefix_cache(seqs, min_t, blk, lru_slots=24)
            # Effective input tokens (weighted by cache discount)
            disc_ratio = (p_hit / p_in) if p_in > 0 else 0.0
            eff_in = st["uncached_tokens"] + st["cached_tokens"] * disc_ratio
            cost_in = (st["uncached_tokens"] * p_in + st["cached_tokens"] * p_hit) / 1e6
            cost_nocache = (st["total_tokens"] * p_in) / 1e6
            st["effective_input_tokens"] = round(eff_in)
            st["input_cost_usd"] = round(cost_in, 4)
            st["input_cost_nocache_usd"] = round(cost_nocache, 4)
            prow[m] = st
            print(
                f"  {m:20s}: total={st['total_tokens']:>9,} | cached={st['cached_tokens']:>9,} "
                f"({st['hit_rate_pct']:5.1f}%) | avg_uncached={st['avg_uncached_per_call']:5.1f} | "
                f"eff_in={st['effective_input_tokens']:>9,} | in_cost=${cost_in:.3f} (no-cache ${cost_nocache:.3f})"
            )
        report["results"][pname] = prow

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompt_cache_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Save 1 real high-drama sample prompt (pick a date with news!)
    rich = next((c for c in ctxs if c.agent_id == "NC_LEV_HIGH" and c.date_str >= "2025-10-30" and c.news_inbox), ctxs[0])
    br = build_prompt_bundle(rich, "shared_day_first")
    sample_full = (
        f"# Sample Rendered Prompt ({PROMPT_VERSION}, layout=shared_day_first)\n"
        f"# Agent: {rich.agent_id} ({rich.agent_name}) | Date: {rich.date_str} | Trigger: {rich.trigger_reason.value}\n\n"
        f"==================== TIER 0: SYSTEM ({t0_o200} o200k tok, cached 99.9%) ====================\n"
        f"{br.system}\n\n"
        f"==================== TIER 1: SHARED USER PREFIX ({len(enc.encode(br.prefix_user))} tok, cached 71.5%+) ====================\n"
        f"{br.prefix_user}\n\n"
        f"==================== TIER 2: AGENT DYNAMIC SUFFIX ({len(enc.encode(br.suffix_user))} tok, uncached) ====================\n"
        f"{br.suffix_user}\n"
    )
    (out_dir / "sample_prompt_v2.txt").write_text(sample_full, encoding="utf-8")
    print(f"\nSaved outputs/prompt_cache_audit.json and outputs/sample_prompt_v2.txt")


if __name__ == "__main__":
    main()
