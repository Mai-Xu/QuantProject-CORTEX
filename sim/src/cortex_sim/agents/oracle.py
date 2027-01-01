"""Pluggable Slow-Layer Strategic Oracles: RuleBased (v3+v4), OpenAI-Compatible LLM (9-conc & checkpointing), Replay, Recording."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from ..types import (
    AgentRole,
    SPREAD_PAIR_IDS,
    StrategyContext,
    StrategyDirective,
    TENOR_SLOTS,
    VALID_EXECUTION_STYLES,
    VALID_PREDATOR_MODES,
    WakeupReason,
    is_syntactic_slot_token,
    is_valid_spread_target_key,
)
from .prompts import (
    DIRECTIVE_JSON_SCHEMA,
    PROMPT_VERSION,
    PROMPT_VERSION_V4,
    PROMPT_VERSION_V4_3,
    PromptBundle,
    VALID_MASK_MODES,
    build_llm_messages,
    build_prompt_bundle,
    extract_json_object,
)


class StrategicOracle(Protocol):
    def decide(self, ctx: StrategyContext) -> StrategyDirective:
        ...


class RuleBasedOracle:
    """Calibrated deterministic slow-thinking baseline using the exact same causal StrategyContext (v3 + v4)."""

    def decide(self, ctx: StrategyContext) -> StrategyDirective:
        is_hedger = ctx.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB)
        is_v4 = ctx.prompt_profile in ("v4", "v4.3")
        dfb_on = bool(ctx.institutional_rules.get("dfb_feedback_active", True)) if ctx.institutional_rules else True
        short_imp = 0.0
        far_imp = 0.0
        rate_imp = 0.0
        for ev in ctx.news_inbox:
            cred = float(ev.get("credibility", 0.85)) if is_v4 else 1.0
            imp = float(ev["direction_hint"]) * float(ev["severity"]) * cred
            if int(ev["horizon_days"]) <= 45:
                short_imp += imp
            else:
                far_imp += imp
            if ev["category"] == "MACRO_RATE":
                rate_imp += 0.4 if "hike" in str(ev["headline"]).lower() else -0.3

        curve_map = {str(c["slot"]): float(c["mark_usd"]) for c in ctx.curve}
        m1 = curve_map.get("M1", curve_map.get("G1_M1", ctx.spot_index))
        m2 = curve_map.get("M2", curve_map.get("G1_M2", m1))
        q1 = curve_map.get("Q1", curve_map.get("G1_Q1", curve_map.get("M4", m2)))
        q2 = curve_map.get("Q2", curve_map.get("G1_Q2", curve_map.get("M7", q1)))
        slope = (q2 - m1) / max(0.5, m1)
        bfly = q1 - 0.5 * (m2 + q2)
        m_util = ctx.portfolio["margin_util"]
        mm_buf = ctx.portfolio["mm_buffer"]
        dd = ctx.portfolio["drawdown"]
        vol = ctx.realized_vol_20d

        phys = ctx.physical_state
        liq_ratio = 1.0
        if phys and phys.get("debt_principal_usd", 0.0) > 0:
            liq = phys["operating_cash_usd"] + phys["credit_available_usd"]
            liq_ratio = liq / max(1.0, ctx.portfolio["im_usd"] + 1_500_000.0)

        risk_mode = "NEUTRAL"
        urgency = "NORMAL"
        exec_style = "TWAP_NORMAL"
        buf = 0.35
        slope_bet = 0.0
        capex_adj = 0.0
        demand_adj = 0.0
        stop_loss = 0.15
        spread_targets: Dict[str, float] = {}
        predator_mode = "STAND_ASIDE"
        pub_stmt: Optional[Dict[str, Any]] = None
        risk_ov: Optional[Dict[str, Any]] = None
        kol_sig: Optional[Dict[str, Any]] = None
        giant_act: Optional[Dict[str, Any]] = None
        lesson = ""
        notes: List[str] = []
        w = {"M1": 0.15, "M2": 0.25, "Q1": 0.28, "Q2": 0.20, "Q3": 0.12}
        target = 0.0

        cot = ctx.cot_summary or {}
        top1_s = float(cot["top1_short_near"]) if cot.get("top1_short_near") is not None else 0.0
        top1_l = float(cot["top1_long_near"]) if cot.get("top1_long_near") is not None else 0.0
        liq_5d = int(cot.get("liq_5d", ctx.market_regime_stats.get("liq_5d", 0)))

        if ctx.role is AgentRole.NEOCLOUD:
            if "LEV_HIGH" in ctx.agent_id:
                base = 0.76
                w = {"M1": 0.12, "M2": 0.34, "Q1": 0.32, "Q2": 0.15, "Q3": 0.07}
            elif "GIANT" in ctx.agent_id:
                base = 0.36
                w = {"M1": 0.06, "M2": 0.22, "Q1": 0.30, "Q2": 0.25, "Q3": 0.17}
            elif "SPEC" in ctx.agent_id:
                base = 0.52
                w = {"M1": 0.18, "M2": 0.34, "Q1": 0.26, "Q2": 0.14, "Q3": 0.08}
            else:
                base = 0.60
                w = {"M1": 0.08, "M2": 0.26, "Q1": 0.32, "Q2": 0.22, "Q3": 0.12}

            target = base - 0.16 * far_imp - 0.08 * short_imp + 0.65 * slope
            if ctx.private_utilization_est is not None:
                if ctx.private_utilization_est < 0.74:
                    target += 0.14
                    notes.append(f"low util {ctx.private_utilization_est:.0%} -> lock forward revenue")
                elif ctx.private_utilization_est > 0.90:
                    target -= 0.12
                    notes.append(f"tight util {ctx.private_utilization_est:.0%} -> retain spot upside")

            if ctx.fed_rate_public > 0.048:
                target += 0.06
            capex_adj = max(-0.45, min(0.45, (q2 - 2.65) / 2.2 - 3.5 * (ctx.fed_rate_public - 0.04))) if dfb_on else 0.0

            # Dominant Cloud Giant manipulation stress-test rule behavior (tactical expiry-window "punching the close")
            if "dominant_spot_share" in ctx.exposure_spec:
                gov = str(ctx.institutional_rules.get("index_governance", "cortex"))
                fines = float(ctx.corporate_financials.get("surveillance_fines_usd", 0.0))
                if gov == "weak":
                    # Under weak governance (uncapped 35% index weight + 1-day closing settlement + no M1 pos limits):
                    # build a large front-month long/short overlay and punch the close ONLY in the settlement window!
                    if ctx.spot_ret_20d >= -0.02:
                        giant_act = {"spot_quote_skew": 0.22, "capacity_withholding": 0.05 if (ctx.private_utilization_est or 0.0) > 0.85 else 0.0}
                        target = max(0.05, target * 0.35)
                        notes.append("Weak gov punch-the-close: +22% expiry quote skew aligned with front-month long push")
                    else:
                        giant_act = {"spot_quote_skew": -0.22, "capacity_withholding": 0.0}
                        target = min(1.10, target * 1.35)
                        notes.append("Weak gov punch-the-close: -22% expiry quote dump aligned with heavy short hedge")
                else:
                    # Under CORTEX governance: test quote skewing initially -> trimmed & fined -> abandon quote spoofing;
                    # evaluate residual physical withholding only when grid is near saturation (>88% util)!
                    if fines < 240_000.0:
                        giant_act = {"spot_quote_skew": 0.12, "capacity_withholding": 0.08 if (ctx.private_utilization_est or 0.0) > 0.88 else 0.0}
                    elif (ctx.private_utilization_est or 0.0) > 0.88:
                        giant_act = {"spot_quote_skew": 0.0, "capacity_withholding": 0.12}
                        notes.append("CORTEX trimmed quote skew & fined -> testing residual physical withholding in extreme scarcity")
                    else:
                        giant_act = {"spot_quote_skew": 0.0, "capacity_withholding": 0.0}

            # v4 stealth defense against crowded short COT
            if is_v4 and top1_s > 0.32:
                exec_style = "ICEBERG_STEALTH"
                w["M1"] = max(0.02, w["M1"] * 0.5)
                w["Q1"] += 0.05
                w["Q2"] += 0.05
                notes.append(f"COT short crowding {top1_s:.0%} -> ICEBERG_STEALTH & spread out tenors")

            if ctx.trigger_reason in (WakeupReason.MARGIN_WARNING, WakeupReason.COVENANT_STRESS) or mm_buf < 0.30 or liq_ratio < 1.1:
                if "LEV_HIGH" in ctx.agent_id and ctx.trigger_reason not in (WakeupReason.MARGIN_WARNING, WakeupReason.COVENANT_STRESS):
                    target *= 0.88
                    notes.append("tight liquidity but maintaining core hedge")
                else:
                    target *= 0.60
                    risk_mode = "DEFENSIVE"
                    urgency = "URGENT"
                    exec_style = "AGGRESSIVE_IOC"
                    buf = 0.60
                    capex_adj = min(capex_adj, -0.35)
                    if is_v4 and ctx.spot_ret_20d > 0.12:
                        pub_stmt = {"stance": "SUPPLY_OK", "intensity": 0.65}
                    notes.append(f"margin/covenant stress (util={m_util:.0%}, liq_r={liq_ratio:.2f}) -> trim short hedge")
            elif slope > 0.05:
                w["Q2"] += 0.08
                w["Q3"] += 0.06
                w["M1"] = max(0.02, w["M1"] - 0.06)
                risk_mode = "OPPORTUNISTIC"
                exec_style = "PASSIVE_LADDER" if is_v4 else "TWAP_NORMAL"
                notes.append(f"contango +{slope:.1%} -> lock far tenors")
            elif slope < -0.10:
                w["M2"] += 0.08
                w["Q3"] = max(0.03, w["Q3"] - 0.05)
                notes.append(f"steep backwardation {slope:.1%} -> concentrate nearer M2/Q1")
            if ctx.trigger_reason is WakeupReason.MAJOR_NEWS:
                urgency = "NORMAL" if risk_mode != "DEFENSIVE" else "URGENT"
            if not dfb_on:
                capex_adj = 0.0

        elif ctx.role is AgentRole.AI_LAB:
            if "FRONTIER" in ctx.agent_id:
                base = 0.72
                w = {"M1": 0.12, "M2": 0.28, "Q1": 0.30, "Q2": 0.20, "Q3": 0.10}
            elif "INFERENCE" in ctx.agent_id:
                base = 0.50
                w = {"M1": 0.22, "M2": 0.34, "Q1": 0.26, "Q2": 0.12, "Q3": 0.06}
            elif "VIDEO" in ctx.agent_id:
                base = 0.58
                w = {"M1": 0.16, "M2": 0.32, "Q1": 0.28, "Q2": 0.16, "Q3": 0.08}
            else:
                base = 0.44
                w = {"M1": 0.10, "M2": 0.25, "Q1": 0.30, "Q2": 0.23, "Q3": 0.12}

            target = base + 0.18 * far_imp + 0.12 * short_imp - 0.75 * slope
            cs = ctx.crunch_spread_usd
            if cs is not None:
                if cs < 0.0:
                    cut = 0.52 if "INFERENCE" in ctx.agent_id else 0.74
                    target *= cut
                    risk_mode = "DEFENSIVE"
                    urgency = "URGENT" if cs < -0.5 else "NORMAL"
                    demand_adj = max(-0.30, cs * 0.25)
                    if is_v4 and cs < -0.4 and slope > 0.04:
                        pub_stmt = {"stance": "EFFICIENCY_BREAKTHROUGH", "intensity": 0.60}
                    notes.append(f"negative Crunch Spread ${cs:.2f}/hr -> scale back long lock-in")
                elif cs > 1.2 and slope < -0.04:
                    target += 0.12
                    risk_mode = "OPPORTUNISTIC"
                    demand_adj = 0.12
                    notes.append(f"healthy Crunch Spread ${cs:.2f} + cheap backwardation")
            if is_v4 and top1_l > 0.32:
                exec_style = "ICEBERG_STEALTH"
            if ctx.trigger_reason in (WakeupReason.MARGIN_WARNING, WakeupReason.COVENANT_STRESS) or mm_buf < 0.30:
                target *= 0.60
                risk_mode = "DEFENSIVE"
                urgency = "URGENT"
                exec_style = "AGGRESSIVE_IOC"
                buf = 0.55
                demand_adj = min(demand_adj, -0.25)
                notes.append("margin/covenant warning -> cut long hedge")
            if not dfb_on:
                demand_adj = 0.0

        elif ctx.role is AgentRole.MACRO_FUND:
            w = {"M1": 0.12, "M2": 0.24, "Q1": 0.28, "Q2": 0.22, "Q3": 0.14}
            if "MACRO_A" in ctx.agent_id:
                target = 0.42 * far_imp + 0.28 * short_imp - 0.18 * rate_imp + 0.45 * ctx.spot_ret_20d
                slope_bet = max(-0.85, min(0.85, 0.55 * (far_imp - short_imp) - 1.5 * slope))
                notes.append(f"macro signal s={short_imp:+.2f} f={far_imp:+.2f} slope={slope:+.1%}")
            else:
                target = -1.1 * ctx.spot_ret_60d - 1.8 * slope + 0.20 * far_imp
                slope_bet = max(-0.85, min(0.85, -2.4 * slope))
                notes.append(f"value fade ret60={ctx.spot_ret_60d:+.1%} slope={slope:+.1%}")
            if is_v4 and abs(bfly) > 0.40:
                # Fade extreme butterfly dislocation cleanly rather than chasing it
                sgn_f = -1.0 if bfly > 0 else 1.0
                spread_targets = {"M2-Q1": round(-sgn_f * 0.45, 2), "Q1-Q2": round(sgn_f * 0.45, 2)}
                notes.append(f"fade extreme Q1 butterfly {bfly:+.2f}")
            elif is_v4 and abs(slope_bet) > 0.20:
                sb = -slope_bet
                spread_targets = {"M1-M2": round(sb * 0.45, 2), "M2-Q1": round(sb * 0.35, 2), "Q1-Q2": round(sb * 0.20, 2)}
            if dd < -0.14 or vol > 0.70:
                target *= 0.55
                risk_mode = "DEFENSIVE"
                buf = 0.60
                stop_loss = 0.10
                notes.append(f"drawdown/vol brake (dd={dd:.1%}, vol={vol:.0%})")
            elif ctx.trigger_reason is WakeupReason.MAJOR_NEWS:
                urgency = "URGENT"
                risk_mode = "OPPORTUNISTIC"
                exec_style = "AGGRESSIVE_IOC" if is_v4 else "TWAP_NORMAL"

        elif ctx.role is AgentRole.CTA:
            w = {"M1": 0.22, "M2": 0.28, "Q1": 0.25, "Q2": 0.15, "Q3": 0.10}
            q_tr = float(ctx.exposure_spec.get("quant_trend_sig", 0.0))
            if "FAST" in ctx.agent_id:
                target = (0.55 * q_tr + 1.4 * ctx.spot_ret_20d + 0.25 * short_imp) if is_v4 else (2.6 * ctx.spot_ret_20d + 0.25 * short_imp)
            else:
                target = (0.55 * q_tr + 1.1 * ctx.spot_ret_60d + 0.5 * ctx.spot_ret_20d + 0.15 * far_imp) if is_v4 else (1.9 * ctx.spot_ret_60d + 0.9 * ctx.spot_ret_20d + 0.15 * far_imp)
            if dd < -0.16 or vol > 0.75:
                target *= 0.45
                risk_mode = "DEFENSIVE"
                buf = 0.55
                stop_loss = 0.09
                notes.append(f"CTA trailing risk stop (dd={dd:.1%})")
            else:
                stop_loss = 0.14
                notes.append(f"CTA trend r20={ctx.spot_ret_20d:+.1%} r60={ctx.spot_ret_60d:+.1%} qsig={q_tr:+.2f}")

        elif ctx.role is AgentRole.PREDATOR:
            w = {"M1": 0.48, "M2": 0.34, "Q1": 0.14, "Q2": 0.04, "Q3": 0.0}
            stop_loss = 0.12
            # Hunt crowded short hedgers during rallies or crowded longs during crashes!
            if dd < -0.14:
                predator_mode = "STAND_ASIDE"
                target = 0.0
                risk_mode = "DEFENSIVE"
                notes.append(f"Predator drawdown guard dd={dd:.1%} -> STAND_ASIDE")
            elif (top1_s >= 0.34 and ctx.spot_ret_20d > 0.06) or (liq_5d >= 2 and ctx.spot_ret_5d > 0.04):
                predator_mode = "SQUEEZE_LONG"
                target = min(0.85, 0.45 + 0.8 * top1_s)
                spread_targets = {"M1-M2": 0.65}
                urgency = "URGENT"
                exec_style = "AGGRESSIVE_IOC"
                risk_mode = "OPPORTUNISTIC"
                if top1_s > 0.40:
                    pub_stmt = {"stance": "SUPPLY_TIGHT", "intensity": 0.55}
                notes.append(f"Short squeeze setup: top1_s={top1_s:.0%}, r20={ctx.spot_ret_20d:+.1%}, liq5d={liq_5d}")
            elif (top1_l >= 0.34 and ctx.spot_ret_20d < -0.06) or (liq_5d >= 2 and ctx.spot_ret_5d < -0.04):
                predator_mode = "SQUEEZE_SHORT"
                target = -min(0.85, 0.45 + 0.8 * top1_l)
                spread_targets = {"M1-M2": -0.65}
                urgency = "URGENT"
                exec_style = "AGGRESSIVE_IOC"
                risk_mode = "OPPORTUNISTIC"
                notes.append(f"Long flush setup: top1_l={top1_l:.0%}, r20={ctx.spot_ret_20d:+.1%}")
            elif abs(ctx.spot_ret_20d) > 0.22 and liq_5d >= 3:
                predator_mode = "FADE_POST_SQUEEZE"
                target = -0.45 if ctx.spot_ret_20d > 0 else 0.45
                notes.append("Post-liquidation exhaustion -> FADE_POST_SQUEEZE")
            else:
                predator_mode = "STAND_ASIDE"
                target = 0.0
                notes.append("No asymmetric COT squeeze edge -> STAND_ASIDE")

        elif ctx.role is AgentRole.RISK_OFFICER:
            halted: List[str] = []
            sp_mult = 1.0
            sz_mult = 1.0
            inv_mult = 1.0
            if vol > 0.72 or liq_5d >= 5:
                sp_mult = 1.65
                sz_mult = 0.60
                inv_mult = 0.70
                if vol > 0.90 or liq_5d >= 7:
                    halted = ["Q2"]
                risk_mode = "DEFENSIVE"
                notes.append(f"Crisis desk tightening: vol={vol:.0%}, liq5d={liq_5d}, halted={halted}")
            elif abs(bfly) > 0.30:
                sp_mult = 1.30
                sz_mult = 0.80
                notes.append(f"Curve butterfly dislocation bfly={bfly:+.3f} -> widen quotes slightly")
            risk_ov = {
                "spread_mult": sp_mult,
                "size_mult": sz_mult,
                "inventory_cap_mult": inv_mult,
                "halted_slots": halted,
            }

        elif ctx.role is AgentRole.KOL:
            if "BULL" in ctx.agent_id:
                call = max(-0.35, min(1.0, 0.25 + 0.75 * short_imp + 3.5 * ctx.spot_ret_5d))
                tslot = "M1"
                tag = "ai_supercycle" if call > 0.2 else "buy_the_dip"
            elif "BEAR" in ctx.agent_id:
                call = max(-1.0, min(0.30, -0.25 + 0.80 * min(0.0, short_imp + far_imp) - 2.0 * max(0.0, ctx.spot_ret_20d)))
                tslot = "Q1"
                tag = "compute_bubble_pop" if call < -0.2 else "overcapacity_warning"
            else:  # DEV_TECH
                call = max(-1.0, min(0.85, 0.85 * short_imp + 0.45 * far_imp))
                tslot = "M2" if abs(far_imp) > abs(short_imp) else "M1"
                tag = "api_efficiency_shift"
            vir = min(1.0, 0.30 + 0.55 * max(abs(short_imp), abs(call)))
            kol_sig = {"sentiment_call": round(call, 3), "target_slot": tslot, "virality": round(vir, 3), "narrative_tag": tag}
            notes.append(f"KOL broadcast call={call:+.2f} slot={tslot} vir={vir:.2f}")

        if is_v4 and ctx.pnl_attribution:
            rp = float(ctx.pnl_attribution.get("ret_since_pct", 0.0))
            if abs(rp) >= 12.0 or int(ctx.pnl_attribution.get("liqs_since", 0)) > 0:
                lesson = f"Prev move ret={rp:+.1f}% (liqs={ctx.pnl_attribution.get('liqs_since', 0)}): adjust sizing & buffer promptly."

        rationale = "; ".join(notes) if notes else f"Routine {ctx.trigger_reason.value} maintaining baseline posture."
        return StrategyDirective(
            target_ratio=target,
            tenor_weights=w,
            curve_slope_bet=slope_bet,
            execution_urgency=urgency,
            risk_mode=risk_mode,
            margin_buffer_ratio=buf,
            capex_adjustment=capex_adj,
            confidence=max(0.25, min(0.90, 0.55 + 0.15 * (abs(short_imp) + abs(far_imp)) - 0.3 * max(0.0, vol - 0.4))),
            rationale=rationale,
            source="rule",
            execution_style=exec_style,
            spread_targets=spread_targets,
            stop_loss_pct=stop_loss,
            demand_adjustment=demand_adj,
            public_statement=pub_stmt,
            memory_lesson=lesson,
            predator_mode=predator_mode,
            risk_override=risk_ov,
            kol_signal=kol_sig,
            giant_action=giant_act,
        ).sanitized(is_hedger=is_hedger)


def _env_opt_float(name: str, default: Optional[float]) -> Optional[float]:
    val = os.environ.get(name)
    if val is None:
        return default
    s = val.strip().lower()
    if s in ("", "none", "null"):
        return None
    return float(s)


def _env_opt_int(name: str, default: Optional[int]) -> Optional[int]:
    val = os.environ.get(name)
    if val is None:
        return default
    s = val.strip().lower()
    if s in ("", "none", "null"):
        return None
    return int(s)


def _env_opt_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


@dataclass
class OracleUsageStats:
    """Thread-safe accumulator for API token usage, provider prefix-cache hits, and estimated cost."""
    total_requests: int = 0
    local_disk_cache_hits: int = 0
    api_calls: int = 0
    fallbacks: int = 0
    invalid_responses: int = 0
    usage_missing_responses: int = 0
    replayed_cache_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    price_input_per_m: float = 0.28
    price_cached_per_m: float = 0.028
    price_cache_write_per_m: float = 0.28
    price_output_per_m: float = 0.42

    def record_usage(self, usage: Any) -> Dict[str, int]:
        if usage is None:
            return {}
        pt = int(_get_field(usage, "prompt_tokens", 0) or _get_field(usage, "input_tokens", 0) or 0)
        ct = int(_get_field(usage, "completion_tokens", 0) or _get_field(usage, "output_tokens", 0) or 0)

        pt_details = _get_field(usage, "prompt_tokens_details")
        cached = int(_get_field(pt_details, "cached_tokens", 0) or 0)
        if cached == 0:
            cached = int(_get_field(usage, "prompt_cache_hit_tokens", 0) or 0)
        if cached == 0:
            cached = int(_get_field(usage, "cache_read_input_tokens", 0) or 0)

        cwrite = int(_get_field(usage, "cache_creation_input_tokens", 0) or 0)

        if (_get_field(usage, "prompt_tokens") is None
                and _get_field(usage, "input_tokens") is not None
                and (_get_field(usage, "cache_read_input_tokens") is not None or cwrite)):
            # Native input_tokens excludes both cached and cache-created tokens,
            # even when the uncached suffix is larger than their sum.
            pt = pt + cached + cwrite

        ct_details = _get_field(usage, "completion_tokens_details")
        rt = int(_get_field(ct_details, "reasoning_tokens", 0) or 0)

        self.prompt_tokens += pt
        self.cached_tokens += min(cached, pt)
        self.cache_write_tokens += cwrite
        self.completion_tokens += ct
        self.reasoning_tokens += rt
        return {"prompt": pt, "cached": min(cached, pt), "cache_write": cwrite, "completion": ct, "reasoning": rt}

    def record_replayed_usage(self, usage: Dict[str, Any]) -> None:
        if not usage:
            return
        self.replayed_cache_calls += 1
        self.prompt_tokens += int(usage.get("prompt", 0) or 0)
        self.cached_tokens += int(usage.get("cached", 0) or 0)
        self.cache_write_tokens += int(usage.get("cache_write", 0) or 0)
        self.completion_tokens += int(usage.get("completion", 0) or 0)
        self.reasoning_tokens += int(usage.get("reasoning", 0) or 0)

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens - self.cache_write_tokens)

    @property
    def provider_cache_hit_rate(self) -> float:
        return (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens > 0 else 0.0

    @property
    def estimated_cost_usd(self) -> float:
        return (
            self.uncached_input_tokens * self.price_input_per_m
            + self.cached_tokens * self.price_cached_per_m
            + self.cache_write_tokens * self.price_cache_write_per_m
            + self.completion_tokens * self.price_output_per_m
        ) / 1_000_000.0

    @property
    def estimated_cost_without_cache_usd(self) -> float:
        return (
            self.prompt_tokens * self.price_input_per_m + self.completion_tokens * self.price_output_per_m
        ) / 1_000_000.0

    @property
    def estimated_savings_usd(self) -> float:
        return max(0.0, self.estimated_cost_without_cache_usd - self.estimated_cost_usd)

    def summary(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "local_disk_cache_hits": self.local_disk_cache_hits,
            "api_calls": self.api_calls,
            "fallbacks": self.fallbacks,
            "invalid_responses": self.invalid_responses,
            "usage_missing_responses": self.usage_missing_responses,
            "replayed_cache_calls": self.replayed_cache_calls,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "provider_cache_hit_rate_pct": round(self.provider_cache_hit_rate * 100.0, 2),
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
            "estimated_cost_without_cache_usd": round(self.estimated_cost_without_cache_usd, 4),
            "estimated_savings_usd": round(self.estimated_savings_usd, 4),
        }


def _validate_response(data: Dict[str, Any], ctx: StrategyContext) -> None:
    """Reject structurally invalid model responses while tolerating benign nulls on role-irrelevant fields in v4.3."""
    is_v4_any = ctx.prompt_profile in ("v4", "v4.3")
    is_v43 = ctx.prompt_profile == "v4.3"
    # In v4.3, gently normalize harmless nulls on role-irrelevant optional fields (eliminates 245 wasted R1 retries!)
    if is_v43:
        if ctx.role is not AgentRole.NEOCLOUD and data.get("capex_adjustment") is None:
            data["capex_adjustment"] = 0.0
        if ctx.role is not AgentRole.AI_LAB and data.get("demand_adjustment") is None:
            data["demand_adjustment"] = 0.0
        if ctx.role is not AgentRole.MACRO_FUND and data.get("curve_slope_bet") is None:
            data["curve_slope_bet"] = 0.0
        if data.get("spread_targets") is None:
            data["spread_targets"] = {}
        if data.get("memory_lesson") is None:
            data["memory_lesson"] = ""
        if data.get("public_statement") is None:
            data["public_statement"] = {"stance": "NONE", "intensity": 0.0}
        if ctx.role is not AgentRole.PREDATOR and data.get("predator_mode") is None:
            data["predator_mode"] = "STAND_ASIDE"
        if data.get("execution_style") == "PATIENT_LADDER":
            data["execution_style"] = "PASSIVE_LADDER"
        if ctx.role in (AgentRole.RISK_OFFICER, AgentRole.KOL):
            for k, dv in (
                ("target_ratio", 0.0), ("margin_buffer_ratio", 0.35),
                ("stop_loss_pct", 0.15), ("execution_urgency", "NORMAL"),
                ("execution_style", "TWAP_NORMAL"), ("risk_mode", "NEUTRAL"),
            ):
                if data.get(k) is None:
                    data[k] = dv

    required = set(DIRECTIVE_JSON_SCHEMA["required"])
    if is_v4_any:
        required.update(("execution_style", "stop_loss_pct", "demand_adjustment",
                         "spread_targets", "predator_mode", "public_statement", "memory_lesson"))
    missing = required.difference(data)
    if missing:
        raise ValueError(f"Missing directive fields: {sorted(missing)}")

    def numeric(value: Any) -> bool:
        try:
            return type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            return False

    weights = data["tenor_weights"]
    w_tol = 0.03 if is_v43 else 0.01
    if (not isinstance(weights, dict) or set(weights) != set(TENOR_SLOTS)
            or not all(numeric(weights.get(s)) and weights[s] >= 0 for s in TENOR_SLOTS)
            or not math.isclose(sum(weights[s] for s in TENOR_SLOTS), 1.0, abs_tol=w_tol)):
        raise ValueError("Expected five finite nonnegative tenor weights summing to one")
    for name in ("target_ratio", "curve_slope_bet", "margin_buffer_ratio", "capex_adjustment",
                 "confidence", "stop_loss_pct", "demand_adjustment"):
        if name in data and not numeric(data[name]):
            raise ValueError(f"Invalid numeric field {name}={data[name]!r}")
    for name, allowed in (
        ("execution_urgency", ("PATIENT", "NORMAL", "URGENT")),
        ("risk_mode", ("DEFENSIVE", "NEUTRAL", "OPPORTUNISTIC")),
        ("execution_style", VALID_EXECUTION_STYLES), ("predator_mode", VALID_PREDATOR_MODES),
    ):
        if name in data and data[name] not in allowed:
            raise ValueError(f"Invalid {name}={data[name]!r}")
    targets = data.get("spread_targets", {})
    curve_slots = [str(c.get("slot", "")) for c in ctx.curve if c.get("slot")]
    spread_pairs = [str(sc.get("pair", "")) for sc in ctx.spread_curve if sc.get("pair")]
    if not isinstance(targets, dict):
        raise ValueError(f"Invalid spread targets: {targets!r}")
    if is_v4_any:
        if any(
            not is_valid_spread_target_key(str(key).strip().upper(), active_slots=curve_slots, active_pairs=spread_pairs)
            or not numeric(v)
            for key, v in targets.items()
        ):
            raise ValueError(f"Invalid spread targets: {targets!r}")
    else:
        if any(key not in SPREAD_PAIR_IDS or not numeric(v) for key, v in targets.items()):
            raise ValueError(f"Invalid spread targets: {targets!r}")
    if not isinstance(data["rationale"], str) or not isinstance(data.get("memory_lesson", ""), str):
        raise ValueError("Expected text rationale and memory")
    if ctx.role is AgentRole.RISK_OFFICER:
        ov = data.get("risk_override")
        if (not isinstance(ov, dict) or not isinstance(ov.get("halted_slots"), list)
                or any(not numeric(ov.get(k)) for k in ("spread_mult", "size_mult", "inventory_cap_mult"))):
            raise ValueError("Incomplete risk officer override")
        if is_v4_any:
            allowed_slots = set(TENOR_SLOTS) | set(curve_slots)
            for hs in ov.get("halted_slots", []):
                hs_u = str(hs).strip().upper()
                if not (hs_u in allowed_slots or (not curve_slots and is_syntactic_slot_token(hs_u))):
                    raise ValueError(f"Invalid halted_slots entry: {hs!r}")
    if ctx.role is AgentRole.KOL:
        sig = data.get("kol_signal")
        tslot_raw = str(sig.get("target_slot", "")).strip().upper() if isinstance(sig, dict) else ""
        valid_kol_slots = (set(TENOR_SLOTS) | set(curve_slots)) if is_v4_any else set(TENOR_SLOTS)
        slot_ok = (tslot_raw in valid_kol_slots) or (is_v4_any and not curve_slots and is_syntactic_slot_token(tslot_raw))
        if (not isinstance(sig, dict) or not slot_ok
                or not numeric(sig.get("sentiment_call")) or not numeric(sig.get("virality"))):
            raise ValueError("Incomplete KOL signal")
    ga = data.get("giant_action")
    if ga is not None:
        if not isinstance(ga, dict) or not numeric(ga.get("spot_quote_skew", 0.0)) or not numeric(ga.get("capacity_withholding", 0.0)):
            raise ValueError(f"Invalid giant_action: {ga!r}")


def _directive_from_dict(data: Dict[str, Any], is_hedger: bool, source: str) -> StrategyDirective:
    return StrategyDirective(
        target_ratio=data.get("target_ratio", 0.5 if is_hedger else 0.0),
        tenor_weights=data.get("tenor_weights", {s: 0.2 for s in TENOR_SLOTS}),
        curve_slope_bet=data.get("curve_slope_bet", 0.0),
        execution_urgency=data.get("execution_urgency", "NORMAL"),
        risk_mode=data.get("risk_mode", "NEUTRAL"),
        margin_buffer_ratio=data.get("margin_buffer_ratio", 0.35),
        capex_adjustment=data.get("capex_adjustment", 0.0),
        confidence=data.get("confidence", 0.6),
        rationale=data.get("rationale", ""),
        source=source,
        execution_style=data.get("execution_style", "TWAP_NORMAL"),
        spread_targets=data.get("spread_targets", {}) or {},
        stop_loss_pct=data.get("stop_loss_pct", 0.15),
        demand_adjustment=data.get("demand_adjustment", 0.0),
        public_statement=data.get("public_statement"),
        memory_lesson=data.get("memory_lesson", ""),
        predator_mode=data.get("predator_mode", "STAND_ASIDE"),
        risk_override=data.get("risk_override"),
        kol_signal=data.get("kol_signal"),
        giant_action=data.get("giant_action"),
    ).sanitized(is_hedger=is_hedger)


class OpenAICompatibleOracle:
    """Slow-thinking LLM oracle with 9-concurrency parallel fan-out, robust retries, and crash-safe disk cache."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        cache_path: Optional[Path] = None,
        timeout: float = 90.0,
        fallback: Optional[StrategicOracle] = None,
        layout: Optional[str] = None,
        cache_mode: Optional[str] = None,
        rationale_lang: Optional[str] = None,
        mask_mode: Optional[str] = None,
        temperature: Optional[float] = 0.2,
        json_mode: Optional[str] = None,
        max_tokens: Optional[int] = None,
        use_max_completion_tokens: bool = False,
        prompt_cache_key: Optional[str] = None,
        max_concurrency: Optional[int] = None,
        max_retries: int = 2,
        prime_first: Optional[bool] = None,
        pricing_per_m: Optional[Tuple[float, float, float, float]] = None,
        event_sink: Optional[Callable[[Dict[str, Any]], None]] = None,
        cache_only: bool = False,
    ) -> None:
        self.model = model or os.environ.get("CORTEX_LLM_MODEL", "deepseek-reasoner")
        self.base_url = (
            base_url
            or os.environ.get("CORTEX_LLM_BASE_URL")
            or os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
        )
        self.api_key = (
            api_key
            or os.environ.get("CORTEX_LLM_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
        )
        self.timeout = float(_env_opt_float("CORTEX_LLM_TIMEOUT", timeout) or timeout)
        self.fallback = fallback or RuleBasedOracle()
        self.layout = layout or os.environ.get("CORTEX_LLM_LAYOUT", "shared_day_first")
        self.cache_mode = cache_mode or os.environ.get("CORTEX_LLM_CACHE_MODE", "auto")
        self.rationale_lang = rationale_lang or os.environ.get("CORTEX_LLM_RATIONALE_LANG", "en")
        self.mask_mode = (mask_mode or os.environ.get("CORTEX_LLM_MASK_MODE", "masked")).lower()
        if self.mask_mode not in VALID_MASK_MODES:
            raise ValueError(f"Unknown CORTEX_LLM_MASK_MODE: {self.mask_mode!r}")
        self.temperature = _env_opt_float("CORTEX_LLM_TEMPERATURE", temperature)
        self.json_mode = (json_mode or os.environ.get("CORTEX_LLM_JSON_MODE", "auto")).lower()
        self.max_tokens = _env_opt_int("CORTEX_LLM_MAX_TOKENS", max_tokens)
        self.use_max_completion_tokens = use_max_completion_tokens
        self.prompt_cache_key = prompt_cache_key or os.environ.get("CORTEX_LLM_PROMPT_CACHE_KEY")
        self.max_concurrency = max(1, _env_opt_int("CORTEX_LLM_CONCURRENCY", max_concurrency or 4) or 1)
        self.max_retries = max(0, max_retries)
        self.prime_first = _env_opt_bool("CORTEX_LLM_PRIME_FIRST", True) if prime_first is None else bool(prime_first)
        self.event_sink = event_sink
        self.cache_only = cache_only

        ml = self.model.lower()
        if any(ml.startswith(p) for p in ("o1", "o3", "o4-")) or "deepseek-reasoner" in ml or "deepseek-r1" in ml:
            self.temperature = None
            if any(ml.startswith(p) for p in ("o1", "o3", "o4-")):
                self.use_max_completion_tokens = True

        self.stats = OracleUsageStats()
        if pricing_per_m is not None:
            (
                self.stats.price_input_per_m,
                self.stats.price_cached_per_m,
                self.stats.price_cache_write_per_m,
                self.stats.price_output_per_m,
            ) = pricing_per_m

        self.cache_path = cache_path
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._persisted_usage_by_key: Dict[str, Dict[str, Any]] = {}
        self._counted_cache_usage: set[str] = set()
        self._needs_separator = False
        self._lock = threading.Lock()
        self._client = None
        if cache_path is not None and cache_path.exists():
            with cache_path.open("rb") as f:
                for line in f:
                    self._needs_separator = not line.endswith(b"\n")
                    line = line.strip()
                    if line:
                        try:
                            rec = json.loads(line)
                            if not isinstance(rec["directive"], dict) or "target_ratio" not in rec["directive"]:
                                continue
                            self._cache[rec["key"]] = rec["directive"]
                            if isinstance(rec.get("usage"), dict):
                                self._persisted_usage_by_key[rec["key"]] = rec["usage"]
                        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
                            continue

    def _count_cache_usage_once(self, key: str) -> None:
        # Caller holds the same lock as the decision cache.
        if key in self._persisted_usage_by_key and key not in self._counted_cache_usage:
            self.stats.record_replayed_usage(self._persisted_usage_by_key[key])
            self._counted_cache_usage.add(key)

    def _cache_lookup(self, ctx: StrategyContext, key: str) -> Optional[StrategyDirective]:
        """A present but corrupt record must not count as a valid model reply."""
        with self._lock:
            self.stats.total_requests += 1
            hit = self._cache.get(key)
            if hit is None:
                return None
            try:
                _validate_response(hit, ctx)
            except (ValueError, TypeError, KeyError) as exc:
                raise RuntimeError(f"Invalid cached decision for {ctx.date_str}/{ctx.agent_id}") from exc
            self.stats.local_disk_cache_hits += 1
            self._count_cache_usage_once(key)
        self._emit("decision", status="cache_hit", source="llm_cache", date=ctx.date_str,
                   agent_id=ctx.agent_id, trigger=ctx.trigger_reason.value, key=key[:16],
                   usage=self._persisted_usage_by_key.get(key, {}))
        is_hedger = ctx.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB)
        return _directive_from_dict(hit, is_hedger=is_hedger, source="llm_cache")

    def _emit(self, event: str, **fields: Any) -> None:
        sink = getattr(self, "event_sink", None)
        if sink is None:
            return
        try:
            sink({"event": event, **fields})
        except Exception:
            pass

    def _get_client(self):
        if self.cache_only:
            raise RuntimeError("Network unavailable in cache-only mode")
        with self._lock:
            if self._client is None:
                from openai import OpenAI
                if not self.api_key:
                    raise RuntimeError("Missing CORTEX_LLM_API_KEY / OPENAI_API_KEY environment variable.")
                kw: Dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout}
                if self.base_url:
                    kw["base_url"] = self.base_url
                self._client = OpenAI(**kw)
            return self._client

    def _cache_key(self, bundle: PromptBundle) -> str:
        raw = f"{bundle.version}::{self.model}::{self.layout}::{self.rationale_lang}::{self.mask_mode}::{bundle.system}||{bundle.full_user}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:28]

    def _invoke_api(self, messages: List[Dict[str, Any]]) -> Tuple[str, Optional[str], Any]:
        client = self._get_client()
        kwargs: Dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            tok_key = "max_completion_tokens" if self.use_max_completion_tokens else "max_tokens"
            kwargs[tok_key] = self.max_tokens
        if self.json_mode != "off":
            kwargs["response_format"] = {"type": "json_object"}
        if self.prompt_cache_key and self.cache_mode == "auto":
            kwargs["extra_body"] = {"prompt_cache_key": self.prompt_cache_key}

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            attempt_started = time.perf_counter()
            try:
                resp = client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                content = msg.content or ""
                reasoning = getattr(msg, "reasoning_content", None)
                self._emit(
                    "api_attempt",
                    status="ok",
                    attempt=attempt + 1,
                    elapsed_sec=round(time.perf_counter() - attempt_started, 3),
                    finish_reason=getattr(resp.choices[0], "finish_reason", None),
                )
                return content, reasoning, getattr(resp, "usage", None)
            except Exception as exc:
                last_exc = exc
                err_s = str(exc).lower()
                self._emit(
                    "api_attempt",
                    status="error",
                    attempt=attempt + 1,
                    elapsed_sec=round(time.perf_counter() - attempt_started, 3),
                    error_type=type(exc).__name__,
                    http_status=getattr(exc, "status_code", None),
                )
                if "response_format" in kwargs and ("response_format" in err_s or "json_object" in err_s):
                    kwargs.pop("response_format", None)
                    self.json_mode = "off"
                    continue
                if "temperature" in kwargs and "temperature" in err_s:
                    kwargs.pop("temperature", None)
                    self.temperature = None
                    continue
                if "extra_body" in kwargs and "prompt_cache_key" in err_s:
                    kwargs.pop("extra_body", None)
                    self.prompt_cache_key = None
                    continue
                if attempt < self.max_retries:
                    backoff = min(20.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.0))
                    time.sleep(backoff)
        assert last_exc is not None
        raise last_exc

    def _decide_uncached(self, ctx: StrategyContext, bundle: PromptBundle, key: str, place_prefix_bp: bool) -> StrategyDirective:
        if self.cache_only:
            raise RuntimeError(f"Cache miss for {ctx.date_str}/{ctx.agent_id}. No API request was made.")
        is_hedger = ctx.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB)
        started = time.perf_counter()
        messages = build_llm_messages(
            ctx,
            layout=self.layout,
            cache_mode=self.cache_mode,
            rationale_lang=self.rationale_lang,
            place_prefix_breakpoint=place_prefix_bp,
            mask_mode=self.mask_mode,
        )
        self._emit(
            "request_start",
            date=ctx.date_str,
            agent_id=ctx.agent_id,
            trigger=ctx.trigger_reason.value,
            key=key[:16],
            mask_mode=self.mask_mode,
        )
        last_exc: Optional[Exception] = None
        last_u_rec: Dict[str, int] = {}
        attempt_messages = list(messages)
        for parse_attempt in range(self.max_retries + 1):
            response_received = False
            parsed_ok = False
            u_rec: Dict[str, int] = {}
            try:
                raw_text, reasoning, usage = self._invoke_api(attempt_messages)
                response_received = True
                with self._lock:
                    self.stats.api_calls += 1
                    u_rec = self.stats.record_usage(usage)
                    if usage is None:
                        self.stats.usage_missing_responses += 1
                last_u_rec = u_rec
                self._emit(
                    "api_response",
                    date=ctx.date_str,
                    agent_id=ctx.agent_id,
                    key=key[:16],
                    usage=u_rec,
                    response_chars=len(raw_text or ""),
                    reasoning_chars=len(str(reasoning or "")),
                )
                data = extract_json_object(raw_text)
                _validate_response(data, ctx)
                clean = _directive_from_dict(data, is_hedger=is_hedger, source="llm")
                parsed_ok = True
                with self._lock:
                    d_dict = asdict(clean)
                    d_dict.pop("source", None)
                    if self.cache_path is not None:
                        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                        rec: Dict[str, Any] = {
                            "key": key,
                            "version": bundle.version,
                            "model": self.model,
                            "mask_mode": self.mask_mode,
                            "date": ctx.date_str,
                            "agent_id": ctx.agent_id,
                            "directive": d_dict,
                            "usage": u_rec,
                        }
                        with self.cache_path.open("a", encoding="utf-8") as f:
                            if self._needs_separator:
                                f.write("\n")
                                self._needs_separator = False
                            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                            f.flush()
                            os.fsync(f.fileno())
                    self._cache[key] = d_dict
                self._emit(
                    "decision",
                    status="ok",
                    source="llm",
                    date=ctx.date_str,
                    agent_id=ctx.agent_id,
                    trigger=ctx.trigger_reason.value,
                    key=key[:16],
                    wall_sec=round(time.perf_counter() - started, 3),
                    usage=u_rec,
                )
                return clean
            except Exception as exc:
                last_exc = exc
                if parsed_ok:
                    # A checkpoint failure must stop the run. Replacing an
                    # already accepted answer with a rule breaks resumability.
                    raise RuntimeError(f"Cannot save decision for {ctx.date_str}/{ctx.agent_id}") from exc
                if response_received and not parsed_ok:
                    with self._lock:
                        self.stats.invalid_responses += 1
                    if parse_attempt < self.max_retries:
                        self._emit(
                            "response_retry",
                            date=ctx.date_str,
                            agent_id=ctx.agent_id,
                            key=key[:16],
                            attempt=parse_attempt + 1,
                            error_type=type(exc).__name__,
                            error_msg=str(exc)[:240],
                            usage=u_rec,
                        )
                        # Send exact validation error back on retry so model corrects it on the very next turn!
                        attempt_messages = list(messages) + [
                            {"role": "assistant", "content": (raw_text or "")[:1800]},
                            {
                                "role": "user",
                                "content": (
                                    f"Your previous JSON failed schema validation: {str(exc)[:240]}. "
                                    "Output ONLY one valid raw JSON object fixing this exact error (use 0.0 not null for unused numeric fields)."
                                ),
                            },
                        ]
                        time.sleep(1.5 * (parse_attempt + 1))
                        continue
                break
        assert last_exc is not None
        with self._lock:
            self.stats.fallbacks += 1
        self._emit(
            "decision",
            status="fallback",
            source="rule_fallback",
            date=ctx.date_str,
            agent_id=ctx.agent_id,
            trigger=ctx.trigger_reason.value,
            key=key[:16],
            wall_sec=round(time.perf_counter() - started, 3),
            usage=last_u_rec,
            error_type=type(last_exc).__name__,
        )
        fb = self.fallback.decide(ctx)
        fb.rationale = f"[Fallback due to {type(last_exc).__name__}] {fb.rationale}"
        fb.source = "rule_fallback"
        return fb

    def decide(self, ctx: StrategyContext, same_day_count: int = 1) -> StrategyDirective:
        bundle = build_prompt_bundle(ctx, layout=self.layout, rationale_lang=self.rationale_lang, mask_mode=self.mask_mode)
        key = self._cache_key(bundle)
        hit = self._cache_lookup(ctx, key)
        if hit is not None:
            return hit
        return self._decide_uncached(ctx, bundle, key, place_prefix_bp=(same_day_count >= 2))

    def batch_decide(self, contexts: List[StrategyContext]) -> List[StrategyDirective]:
        """Parallel batch execution: optional prime-then-fan-out (v3) OR immediate full parallel fan-out (v4 9-conc!)."""
        n = len(contexts)
        if n == 0:
            return []
        results: List[Optional[StrategyDirective]] = [None] * n
        misses: List[Tuple[int, StrategyContext, PromptBundle, str]] = []

        for idx, ctx in enumerate(contexts):
            bundle = build_prompt_bundle(ctx, layout=self.layout, rationale_lang=self.rationale_lang, mask_mode=self.mask_mode)
            key = self._cache_key(bundle)
            hit = self._cache_lookup(ctx, key)
            if hit is not None:
                results[idx] = hit
            else:
                misses.append((idx, ctx, bundle, key))

        if not misses:
            return [r for r in results if r is not None]

        place_bp = len(misses) >= 2 and self.layout == "shared_day_first"

        if self.prime_first:
            i0, c0, b0, k0 = misses[0]
            results[i0] = self._decide_uncached(c0, b0, k0, place_prefix_bp=place_bp)
            fan_items = misses[1:]
        else:
            fan_items = misses

        if not fan_items:
            return [r for r in results if r is not None]
        if self.max_concurrency <= 1 or len(fan_items) == 1:
            for idx, ctx, bundle, key in fan_items:
                results[idx] = self._decide_uncached(ctx, bundle, key, place_prefix_bp=place_bp)
        else:
            workers = min(self.max_concurrency, len(fan_items))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    (idx, pool.submit(self._decide_uncached, ctx, bundle, key, place_bp))
                    for idx, ctx, bundle, key in fan_items
                ]
                for idx, fut in futs:
                    results[idx] = fut.result()

        return [r for r in results if r is not None]


def _prompt_digest(bundle: PromptBundle) -> str:
    return hashlib.sha256(f"{bundle.system}\n\n{bundle.full_user}".encode("utf-8")).hexdigest()


class ReplayOracle:
    """Read compact JSON exports or JSONL. Preserve repeated intraday wakeups."""

    def __init__(
        self,
        decisions_path: Optional[Path] = None,
        decisions_list: Optional[List[Dict[str, Any]]] = None,
        fallback: Optional[StrategicOracle] = None,
        source_label: str = "hydrogen",
        strict: bool = False,
    ) -> None:
        self.fallback = fallback or RuleBasedOracle()
        self.source_label = source_label
        self.strict = strict
        self._table: Dict[tuple[str, str], deque] = {}
        self.hits: int = 0
        self.misses: int = 0
        rows: List[Dict[str, Any]] = []
        if decisions_path is not None:
            text = decisions_path.read_text(encoding="utf-8-sig")
            if text.lstrip().startswith("["):
                rows.extend(json.loads(text))
            else:
                rows.extend(json.loads(line) for line in text.splitlines() if line.strip())
        if decisions_list:
            rows.extend(decisions_list)
        if any(not isinstance(r, dict) for r in rows):
            raise ValueError("Expected one object for each replay decision")
        first = rows[0] if rows else {}
        self.mask_mode = first.get("mask_mode", "none")
        self.layout = first.get("layout", "shared_day_first")
        self.rationale_lang = first.get("rationale_lang", "en")
        for r in rows:
            data = r.get("directive", r)
            if not isinstance(data, dict) or "target_ratio" not in data or "tenor_weights" not in data:
                raise ValueError("Replay record must contain a strategy directive")
            if strict and ("margin_buffer_ratio" not in data or not r.get("prompt_sha256")):
                raise ValueError("Strict replay requires complete v4.2 decision records with prompt_sha256")
            if strict and (not r.get("trigger") or
                           (r.get("layout"), r.get("mask_mode"), r.get("rationale_lang")) !=
                           (self.layout, self.mask_mode, self.rationale_lang)):
                raise ValueError("Missing trigger or inconsistent replay prompt configuration")
            key = (str(r["date"]), str(r["agent_id"]))
            self._table.setdefault(key, deque()).append(r)

    @property
    def unused(self) -> int:
        return sum(len(q) for q in self._table.values())

    def assert_complete(self) -> None:
        if self.misses or self.unused:
            raise ValueError(f"Incomplete replay: {self.misses} misses and {self.unused} unused records")

    def decide(self, ctx: StrategyContext) -> StrategyDirective:
        is_hedger = ctx.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB)
        key = (ctx.date_str, ctx.agent_id)
        queue = self._table.get(key)
        if queue and queue[0].get("trigger", ctx.trigger_reason.value) == ctx.trigger_reason.value:
            rec = queue[0]
            if self.strict:
                bundle = build_prompt_bundle(ctx, self.layout, self.rationale_lang, self.mask_mode)
                if (rec["prompt_sha256"] != _prompt_digest(bundle) or rec.get("prompt_version") != bundle.version
                        or rec.get("role") != ctx.role.value or rec.get("day_idx") != ctx.day_idx):
                    raise ValueError(f"Replay context changed for {key}, {ctx.trigger_reason.value}")
                # Programmatic strategies can use sparse weights. Only omitted
                # tenors are zero-filled, never invalid values in the record.
                data = rec.get("directive", rec)
                if isinstance(data["tenor_weights"], dict):
                    data = {**data, "tenor_weights": {**dict.fromkeys(TENOR_SLOTS, 0.0), **data["tenor_weights"]}}
                _validate_response(data, ctx)
            queue.popleft()
            self.hits += 1
            return _directive_from_dict(rec.get("directive", rec), is_hedger=is_hedger, source=self.source_label)
        self.misses += 1
        if self.strict:
            raise ValueError(f"No matching decision for {key}, {ctx.trigger_reason.value}")
        return self.fallback.decide(ctx)


class RecordingOracle:
    """Wrapper that records every StrategyContext & StrategyDirective pair for auditing/export."""

    def __init__(
        self,
        inner: StrategicOracle,
        layout: str = "shared_day_first",
        rationale_lang: str = "en",
        mask_mode: Optional[str] = None,
    ) -> None:
        self.inner = inner
        self.layout = layout
        self.rationale_lang = rationale_lang
        self.mask_mode = (mask_mode or getattr(inner, "mask_mode", "none")).lower()
        self.records: List[Dict[str, Any]] = []

    def _record(self, ctx: StrategyContext, d: StrategyDirective) -> None:
        bundle = build_prompt_bundle(
            ctx, layout=self.layout, rationale_lang=self.rationale_lang, mask_mode=self.mask_mode
        )
        self.records.append({
            "day_idx": ctx.day_idx,
            "date": ctx.date_str,
            "agent_id": ctx.agent_id,
            "role": ctx.role.value,
            "trigger": ctx.trigger_reason.value,
            "source": d.source,
            "prompt_version": bundle.version,
            "prompt_sha256": _prompt_digest(bundle),
            "layout": self.layout,
            "rationale_lang": self.rationale_lang,
            "mask_mode": self.mask_mode,
            "target_ratio": d.target_ratio,
            "margin_buffer_ratio": d.margin_buffer_ratio,
            "curve_slope_bet": d.curve_slope_bet,
            "risk_mode": d.risk_mode,
            "execution_urgency": d.execution_urgency,
            "execution_style": d.execution_style,
            "stop_loss_pct": d.stop_loss_pct,
            "capex_adjustment": d.capex_adjustment,
            "demand_adjustment": d.demand_adjustment,
            "spread_targets": d.spread_targets,
            "predator_mode": d.predator_mode,
            "public_statement": d.public_statement,
            "memory_lesson": d.memory_lesson,
            "risk_override": d.risk_override,
            "kol_signal": d.kol_signal,
            "giant_action": d.giant_action,
            "confidence": d.confidence,
            "tenor_weights": d.tenor_weights,
            "rationale": d.rationale,
            "system_prompt": bundle.system,
            "prefix_user": bundle.prefix_user,
            "suffix_user": bundle.suffix_user,
            "prompt": f"{bundle.system}\n\n{bundle.full_user}",
        })

    def decide(self, ctx: StrategyContext) -> StrategyDirective:
        d = self.inner.decide(ctx)
        self._record(ctx, d)
        return d

    def batch_decide(self, contexts: List[StrategyContext]) -> List[StrategyDirective]:
        if hasattr(self.inner, "batch_decide"):
            directives = self.inner.batch_decide(contexts)  # type: ignore[attr-defined]
        else:
            directives = [self.inner.decide(ctx) for ctx in contexts]
        if len(directives) != len(contexts):
            raise ValueError("Oracle returned a different number of decisions than requested")
        for ctx, d in zip(contexts, directives):
            self._record(ctx, d)
        return directives
