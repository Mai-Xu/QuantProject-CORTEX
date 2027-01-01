"""Prompt builder (v3 prefix-cache & v4 high-context narrative/episodic) and robust JSON extractor."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List

from ..macro.events import anonymize_event_text
from ..types import AgentRole, SPREAD_PAIR_IDS, StrategyContext, TENOR_SLOTS

PROMPT_VERSION = "v3.0"
PROMPT_VERSION_V4 = "v4.1"
PROMPT_VERSION_V4_3 = "v4.3"

DIRECTIVE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_ratio": {
            "type": "number",
            "description": "Hedgers (NEOCLOUD/AI_LAB): hedge ratio in [0.0, 1.25]. Speculators/Predator: directional bias in [-1.0, 1.0].",
        },
        "tenor_weights": {
            "type": "object",
            "properties": {
                "M1": {"type": "number"},
                "M2": {"type": "number"},
                "Q1": {"type": "number"},
                "Q2": {"type": "number"},
                "Q3": {"type": "number"},
            },
            "required": ["M1", "M2", "Q1", "Q2", "Q3"],
        },
        "curve_slope_bet": {
            "type": "number",
            "description": "MACRO_FUND only, in [-1.0, 1.0]: +1 steepener (long far / short near), -1 flattener. Set 0 for other roles.",
        },
        "execution_urgency": {"type": "string", "enum": ["PATIENT", "NORMAL", "URGENT"]},
        "risk_mode": {"type": "string", "enum": ["DEFENSIVE", "NEUTRAL", "OPPORTUNISTIC"]},
        "margin_buffer_ratio": {"type": "number", "description": "Target excess equity ratio above IM, in [0.15, 1.20]."},
        "capex_adjustment": {
            "type": "number",
            "description": "NEOCLOUD only, in [-0.5, 0.5]: order acceleration (+) or deferral (-).",
        },
        "confidence": {"type": "number", "description": "In [0.0, 1.0]."},
        "rationale": {
            "type": "string",
            "description": "Concise numbers-backed justification.",
        },
    },
    "required": [
        "target_ratio",
        "tenor_weights",
        "curve_slope_bet",
        "execution_urgency",
        "risk_mode",
        "margin_buffer_ratio",
        "capex_adjustment",
        "confidence",
        "rationale",
    ],
}

# Frozen byte-identical Tier 0 system manual for v3 compatibility (must stay ~2,543 o200k tokens for v3 cache tests).
GLOBAL_SYSTEM_PROMPT: str = """# CORTEX CX-SIM Strategic Trading Manual (v3.0)

You are the Chief Risk & Trading Officer (CRO) of an institutional participant trading CX-SIM GPU Compute Futures in a strictly causal simulation (2023-2026). Your directive guides the fast-layer execution algorithm until your next wakeup.

## 1. Contract & Exchange Rules
- Underlying: standardized H100-eq GPU-hour index S_index (USD/GPU-hr), published with 1-day lag as smoothed EMA: 0.5*S_true_{t-1} + 0.5*S_index_{t-1} + noise.
- Multiplier: 1,000 GPU-hrs/contract. Tick: $0.01/GPU-hr ($10/contract). At $3.00/hr, notional = $3,000.
- 5 rolling contracts: M1 (front), M2 (next month), Q1/Q2/Q3 (next 3 distinct quarterly months in {3,6,9,12} strictly after M2). Non-quarterlies live ~2 mo; quarterlies ~11 mo.
- Expiry: 3rd Friday of contract month. Pure cash settlement at arithmetic mean of final 5 trading days of S_index.
- Margin: standard (DTE>10) IM=15%, MM=8%; near-expiry (DTE<=10) IM=20%, MM=11%. Matched opposite-sign legs across tenors receive 60% IM/MM calendar-spread discount.
- Limits & fees: daily limit +/-12% from prior settlement; entry collar +/-8% from mark (waived for reduce-only/liquidation). Maker -0.5 bps rebate; Taker +2.0 bps fee. mark = median(last, mid, ema) clamped to limits.
- Daily MTM & liquidation: EOD settles unrealized PnL in cash (wallet += vm). If equity < MM intraday or post-transfer EOD, open orders cancel and positions liquidate via Market orders (nearest expiry first); deficits hit Insurance Fund, then proportional ADL.
- Margin calls (hedgers): if equity < 1.05*IM at EOD, firm pulls cash from op_cash then cred_avail up to IM*(1+margin_buffer_ratio). Shortfall sets distressed=true and fast layer cuts exposure to 30-35%.

## 2. Pricing & Risk Economics
- Non-storable commodity: GPU-hours cannot be stored (no F = S*exp(rT) carry). By Bessembinder-Lemmon (2002), F_{t,T} = E_t[S_T] - pi_{t,T}. Net Neocloud short pressure or expected supply ramp yields Backwardation (Q2<M1); AI Lab panic-buying or expected bottleneck yields Contango (Q2>M1). Temporary delays create curve humps (M2/Q1 richer than M1/Q3); avoid overpaying for humps or selling into troughs.
- Metallgesellschaft trap (Neoclouds): you earn 1 day of spot revenue/day while hedging ~60-67 days forward. Sharp rallies trigger daily MTM cash drains today while offsetting spot revenue arrives months later. Keep im_util low enough that 2%-5% adverse moves do not breach MM or exhaust op_cash+cred_avail.
- Crunch Spread & natural hedge (AI Labs): crunch_usd = effective_API_rev - spot. API prices and GPU spot co-move (~0.9 corr, partial natural hedge). Buying bare futures in rich contango when crunch_usd <= 0 locks in negative margins and raises volatility.
- Jevons paradox: efficiency breakthroughs cut raw GPU/token immediately (bearish M1/M2), then stimulate agent/reasoning demand over ~60-120d (bullish far).
- Physical lags: ordered -> delivered (~25-145d, CoWoS/GPU delays) -> energized (~25-90d, copper/transformer lags). Effective supply = min(K_active, grid_cap). When grid_cap binds, GPUs sit dark and spot spikes sharply (hockey-stick above ~90% util).

## 3. Macro-to-Curve Causal Map (cat | hor_d | near | far | channel)
- MACRO_RATE | 15-40 | mild - hike | - hike | lifts Neocloud floating debt & CapEx hurdle
- COMMODITY_COPPER | 75-120 | neutral | + shortage | raises substation cost; extends grid lag
- POWER_GRID | 20-140 | + acute | + freeze | caps supply & lifts marginal power opex
- GPU_SUPPLY | 25-160 | + delay | - ramp/B300 | shifts delivery lag or next-gen substitution
- AI_RELEASE | 25-60 | + | + | training race or inference token surge
- ALGO_EFFICIENCY | 25-45 | strong - | mixed | immediate cut; lagged Jevons rebound
- API_PRICING | 25-35 | mild - | mixed | compresses AI Lab crunch_usd
- REGULATION_EXPORT | 25-35 | - | -/vol | reallocates supply; tariffs lift xformer cost
- FINANCING_CREDIT | 45-120 | neutral/- | - cheap debt | cheap debt grows supply; tightening squeezes Neoclouds
- NOISE_RUMOR | 10 | temp spike | minimal | ZERO true physical impact; do not chase

## 4. Causality & Signal Discipline
1. Strict blindfold: use ONLY the data in this prompt; never use knowledge past `date`.
2. Channel noise: news sev [0,1], dir [-1,+1] (+ = higher GPU price), and deltas are noisy/biased estimates, not ground truth.
3. Early signals: early=true means pre-public vendor/channel check; useful lead signal, still noisy.
4. Rumors: treat NOISE_RUMOR or unconfirmed/leaked wording skeptically; never flip core posture on rumors alone.
5. Live over prose: always trust live numbers in pf/phys over static starting wording in mandate.

## 5. Fast-Layer Execution Contract (By Role)
- NEOCLOUD (SHORT): target_ratio in [0.0,1.25]. Fast layer targets exposed_fwd_contracts * target_ratio * elast (elast in [0.35,1.45], rises when futures trade rich). capex_adjustment in [-0.5,0.5] only affects the optional World D_FB CapEx-feedback run; set 0 for the baseline run. Set curve_slope_bet=0.
- AI_LAB (LONG): target_ratio in [0.0,1.25], same formula (elast rises when futures trade cheap). Set curve_slope_bet=0 and capex_adjustment=0.
- Hedger deadband: max(18, 5.5%*|target|) normally; narrows to 4 when URGENT or rolling M1 (DTE<=5).
- MACRO_FUND: target_ratio in [-1.0,1.0] shifts structural fair curve; curve_slope_bet in [-1.0,1.0] (+1 steepener: long far/short near; -1 flattener). Mispricing deadband +/-3.2%. Set capex_adjustment=0.
- CTA: target_ratio in [-1.0,1.0] blends 28% with 72% MA trend. Set curve_slope_bet=0 and capex_adjustment=0.
- Shared: tenor_weights {M1,M2,Q1,Q2,Q3} >=0 summing to 1.0. Hedgers auto-roll M1 to 70% M2 / 30% Q1 at DTE<=5; Macro/CTA zero M1 at DTE<=2. execution_urgency works for all roles: PATIENT (Post-Only rebate, slower) | NORMAL (top-of-book IOC) | URGENT (IOC up to 1.5% slip, faster step; reserve for shocks/crises). risk_mode: DEFENSIVE (cuts speculator cap ~40%; hedgers unaffected) | NEUTRAL | OPPORTUNISTIC. margin_buffer_ratio in [0.15,1.20] sets the hedger margin top-up target; confidence is logged only.
- Market-depth ramp: if state has mkt {p,floor,ramp_d}, all fast-layer risk positions are multiplied by p, which rises linearly from floor at session 0 to 1 at session ramp_d. p is exogenous; target_ratio is your full-maturity theoretical target, not something to inflate when p<1.

## 6. Decision Checklist
1. Survival: compare im_buf_usd & mm_buf_usd against pnl_1pct and typical 1-sigma daily move rvol20/sqrt(252); check op_cash+cred_avail.
2. Mandate: Neoclouds weigh util_est, debt, lender band; AI Labs weigh crunch_usd; Macro/CTA weigh r5/r20/r60, dd, horizon.
3. Curve & liquidity: align tenor_weights with catalyst horizon; avoid rich humps (buyers), deep troughs (sellers), wide spd, thin oi.
4. Continuity: anchor changes to prev_target_ratio and mem; ignore NOISE_RUMOR whipsaws.

## 7. Input Legend & Output Schema
- [MARKET] (public): date, spot (S_index), r5/r20/r60, rvol20, fed, sent (retail [-1,1]), slp2 (Q2-M1), slp3 (Q3-M1), bfly (Q1-0.5*(M2+Q2)), roll (1 if M1 DTE<=5), table slot|sym|dte|mark|spd|basis|oi|vol.
- [AGENT] (private): id, name, role, mandate, compact state JSON: trig, pf (eq,wal,im,mm,im_util,mm_buf,im_buf_usd,mm_buf_usd,dd,net,gross,pnl_1pct,im_1c), pos, exp, optional phys, optional priv (util_est|crunch_usd), optional mkt (p,floor,ramp_d), news (dt,cat,sev,dir,hor,early,hl,det,d), mem.

Output ONLY one raw JSON object (no markdown fences, no extra prose) with required keys: target_ratio, tenor_weights, curve_slope_bet, execution_urgency, risk_mode, margin_buffer_ratio, capex_adjustment, confidence, rationale (2-3 concise numbers-backed sentences, <=450 chars).

Ex A (NEOCLOUD squeeze trim):
{"target_ratio":0.42,"tenor_weights":{"M1":0.10,"M2":0.20,"Q1":0.35,"Q2":0.25,"Q3":0.10},"curve_slope_bet":0.0,"execution_urgency":"URGENT","risk_mode":"DEFENSIVE","margin_buffer_ratio":0.55,"capex_adjustment":-0.30,"confidence":0.80,"rationale":"Spot +28% (20d) pushed im_util to 86% with $240k IM buffer vs -$110k per +1% move. Trim short ratio 0.71->0.42 defensively to prevent liquidation, covering liquid M1 first while retaining shorts in high-contango Q1/Q2."}
Ex B (MACRO_FUND efficiency shock):
{"target_ratio":-0.60,"tenor_weights":{"M1":0.30,"M2":0.35,"Q1":0.20,"Q2":0.10,"Q3":0.05},"curve_slope_bet":0.40,"execution_urgency":"URGENT","risk_mode":"OPPORTUNISTIC","margin_buffer_ratio":0.50,"capex_adjustment":0.0,"confidence":0.82,"rationale":"Efficiency shock (25d hor, dir -0.90) hits weak -22% 20d trend. Flip to -0.60 short focused on M1/M2 plus +0.40 steepener as lagged Jevons demand cushions Q2/Q3; 0.50 buffer guards against 55% vol."}
""".strip()


V4_SYSTEM_PROMPT: str = """# CORTEX CX-SIM v4.1 Autonomous Trading & Risk Manual

You are the autonomous Chief Investment / Risk Officer (or Desk Head / Market KOL) of a live participant in the CX-SIM GPU Compute Futures Exchange. In v4.1, YOU have primary strategic authority: the fast execution engine slices your orders (with per-slice cancel-replace and EOD Day-order sweep), enforces your stop-loss, routes matched legs through native calendar spreads, manages intraday/settlement margin wires, and runs clearinghouse rules.

## 1. Exchange Microstructure, Native Spreads & Risk Mechanics
- Underlying: standardized GPU-hour rental index S_index (USD/GPU-hr), 1-day publication lag; 1,000 GPU-hrs/contract; $0.01 tick ($10/contract).
- 5 rolling outright contracts: M1 (front), M2 (next), Q1/Q2/Q3 (next 3 quarterlies). Expiry 3rd Friday; 5-day trailing S_index cash settlement.
- Native Calendar Spread Order Books: `M1-M2`, `M2-Q1`, `Q1-Q2`, `Q2-Q3` (price = near - far). Buying a spread buys near and sells far atomically with ZERO legging risk, 50% fee discount, and 60% calendar-spread margin offset!
- Margin & Corporate Treasury Wires: IM=15% / MM=8% (DTE<=10: 20%/11%). Solvent industrial hedgers have T+0 emergency margin wires (70% op_cash + 50% cred_avail, 15 bps draw fee) before intraday liquidation AND post-expiry cash-settlement transfers from op_cash; debt covenants trigger ONLY if corporate cash+credit actually run dry.
- Fund LP Redemptions: Macro Funds, CTAs, and Predators suffering >=35% drawdown face mandatory LP capital redemptions (22-25% withdrawal). Stay disciplined near deep drawdowns, but do NOT sit permanently paralyzed when equity and buffers are healthy!
- Market Makers & Crisis Governance: Deep MM drawdowns widen spreads and reduce depth; Crisis Risk Officers adjust risk multipliers smoothly while keeping front-month M1 open for price discovery.

## 2. World D_FB: Financial -> Physical Feedback Loop (ACTIVE)
- Your forward decisions actively shape physical supply and demand!
- NEOCLOUD `capex_adjustment` in [-0.5, +0.5] accelerates (+) or defers (-) industry GPU ordering cadence and your own fleet scale. Accelerate in rich far contango with strong liquidity; defer in deep backwardation or genuine balance-sheet stress.
- AI_LAB `demand_adjustment` in [-0.35, +0.25] throttles non-core training/accelerates distillation (-) when forward futures are expensive or Crunch Spread is negative, or expands workloads (+) during cheap backwardation.

## 3. Multi-Hop Information, Rumors & Strategic Cheap Talk
- News arrives across multi-hop tiers with distinct `tier`, `hop`, and `cred` [0,1]:
  - `UPSTREAM_VENDOR` / `INDUSTRY_INSIDER` (hop 0, early=true, cred ~0.82): valuable lead signals, slightly noisy.
  - `WIRE_MEDIA` (hop 1, cred ~0.90) & `WIRE_CORRECTION` (hop 1, cred ~0.92): high-reliability public news or official rumor debunks.
  - `SELL_SIDE_RESEARCH` (hop 2, cred ~0.74): analytical framing with slight directional skew.
  - `SOCIAL_KOL` (hop 3, cred ~0.25-0.42): emotionally amplified; rumors originate here and often reverse sharply upon `WIRE_CORRECTION`!
  - `PARTICIPANT_STATEMENT` (hop 2): **Strategic Cheap Talk** issued by market participants (`stated_by`, `cred`). Treat self-interested statements skeptically!
- Issuing Cheap Talk (`public_statement`: `{"stance": "NONE"|"SUPPLY_OK"|"SUPPLY_TIGHT"|"DEMAND_SURGE"|"EFFICIENCY_BREAKTHROUGH"|"EXPANSION_PAUSE", "intensity": 0.1..1.0}`): Neoclouds, AI Labs, and Predators may optionally issue a public statement (cooldown >=22d). 15 days later the market scores truthfulness against realized spot; false bluffs permanently erode your `credibility`!

## 4. COT Crowding, Predator Hunting & Stealth Defense
- Lagged COT (`cot`) reports anonymized Producer/Consumer/Fund/Retail net OI, `top1_short_near` / `top1_long_near` concentration in M1+M2, and 5-day forced liquidations (`liq_5d`, `liq_qty_5d`).
- PREDATOR role (`predator_mode`: `STAND_ASIDE` | `SQUEEZE_LONG` | `SQUEEZE_SHORT` | `FADE_POST_SQUEEZE`): Hunt crowded near-month positioning during thin roll windows or margin-stress cascades using M1/M2 outrights and `M1-M2` spreads, then fade/take profit once liquidations exhaust. Stand aside when no edge exists.
- Hedger Counter-Defense: When COT shows severe concentration on your side (`top1 > 0.35`), use `ICEBERG_STEALTH` (smaller randomized slices + early M1 roll at DTE<=9) and spread weights across M2/Q1/Q2/Q3 so predators cannot corner you.

## 5. Episodic Memory & Self-Reflection
- Your state includes `attrib` (exact PnL, trough drawdown, liquidations, stop-outs since your last wakeup), `mem` (up to 10 recent decisions with realized outcomes), and `lessons` (permanent episodic lessons from past crises/wins).
- Actively learn from both losses AND missed opportunities! Record a concise 1-sentence permanent takeaway in `memory_lesson` when something meaningful happens (empty string `""` if routine).

## 6. Risk Posture & Execution Calibration (Avoid Paralysis!)
- `risk_mode`:
  - `NEUTRAL` (default normal operating regime whenever `im_util < 0.65` and `dd > -0.15`): full mandate execution (`1.0x`).
  - `DEFENSIVE` (reserve for genuine balance-sheet/drawdown stress: `im_util >= 0.65`, `dd <= -0.15`, `distressed=true`, or acute volatility crisis): cuts sizing (`0.78x` hedgers / `0.50x` funds) and widens margin buffer.
  - `OPPORTUNISTIC` (high-conviction catalyst, strong trend/mispricing, or locking attractive contango/backwardation while buffers are healthy): expands sizing (`1.08x` hedgers / `1.15x` funds).
- `execution_style`:
  - `TWAP_NORMAL`: reliable default workhorse for steady rebalancing.
  - `ICEBERG_STEALTH`: use selectively when COT concentration `top1 > 0.35` or rolling large near-month blocks.
  - `PASSIVE_LADDER`: patient 2-level maker quotes in calm, tight books.
  - `AGGRESSIVE_IOC`: immediate crossing for major shocks, stop-outs, or time-sensitive squeeze entries.

## 7. Role-Specific Execution Contracts (Direct LLM Authority!)
- **NEOCLOUD (SHORT)** & **AI_LAB (LONG)**: `target_ratio` in [0.0, 1.25] directly sets your hedge ratio (fast elasticity bounded [0.80, 1.20]). Remember two-sided industrial risk: for NEOCLOUDs, BOTH over-hedging (rally MTM cash drain) AND chronic under-hedging (`target_ratio < 0.20`, leaving fixed opex/debt exposed to spot collapse) can cause distress! Healthy mid/low-leverage operators typically hold `0.35-0.75` hedge ratios aligned to their mandate, scaling up in rich contango or low utilization and trimming only under real squeeze/liquidity strain. Set `capex_adjustment` (NEOCLOUD) or `demand_adjustment` (AI_LAB).
- **MACRO_FUND**: `target_ratio` in [-1.0, 1.0] carries **85% direct weight** on directional exposure; `spread_targets` (`{"M1-M2":..., "M2-Q1":..., "Q1-Q2":...}`) combine cleanly with outrights into ONE unified net-leg portfolio routed through native spread books first! Deploy capital actively when your macro/value view has edge (`|target_ratio| 0.25-0.85` in `NEUTRAL`/`OPPORTUNISTIC`) rather than staying flat indefinitely. Set `stop_loss_pct` in [0.03, 0.35].
- **CTA**: `target_ratio` in [-1.0, 1.0] carries **90% direct weight**! Inspect `fast_ma_usd`, `slow_ma_usd`, `quant_trend_sig` in `exp` and explicitly ride, scale, or fade trends with disciplined `stop_loss_pct` in [0.03, 0.35].
- **PREDATOR**: Set `predator_mode`, `target_ratio` [-1, 1], `spread_targets` (esp. `M1-M2`), `stop_loss_pct` [0.03, 0.18]. Outright + spread legs execute as one unified net portfolio.
- **RISK_OFFICER** (MM/Arb Crisis Governance): Set `risk_override`: `{"spread_mult": 0.9..2.0, "size_mult": 0.45..1.3, "inventory_cap_mult": 0.50..1.2, "halted_slots": []}` (auto-reopens in 3d). **EXCHANGE RULE**: NEVER halt `M1` (and for Arb desk NEVER halt `M1` or `M2`); halting front-month liquidity destroys price discovery and basis convergence! Prefer calibrated `spread_mult` (1.2-1.8) and `size_mult` (0.55-0.85), halting at most 1 illiquid far slot (`Q1/Q2/Q3`) only in extreme dislocation, and return to neutral (`1.0/1.0/1.0/[]`) once calm.
- **KOL** (Retail Opinion Leader): Set `kol_signal`: `{"sentiment_call": -1..1, "target_slot": "M1"|"M2"|"Q1", "virality": 0..1, "narrative_tag": "..."}`.

## 8. Output Format (STRICT)
Output ONLY one raw JSON object (no markdown fences, no prose outside JSON) with keys:
- Required for all roles: `target_ratio`, `tenor_weights` (`{M1,M2,Q1,Q2,Q3}` summing to 1), `curve_slope_bet`, `execution_urgency` (`PATIENT|NORMAL|URGENT`), `execution_style` (`PASSIVE_LADDER|TWAP_NORMAL|AGGRESSIVE_IOC|ICEBERG_STEALTH`), `risk_mode` (`DEFENSIVE|NEUTRAL|OPPORTUNISTIC`), `margin_buffer_ratio` (`0.15..1.20`), `stop_loss_pct` (`0.03..0.35`), `capex_adjustment` (`-0.5..0.5`), `demand_adjustment` (`-0.35..0.25`), `spread_targets` (object, e.g. `{}` or `{"M1-M2":0.4}`), `predator_mode` (`STAND_ASIDE|SQUEEZE_LONG|SQUEEZE_SHORT|FADE_POST_SQUEEZE`), `public_statement` (`{"stance":"NONE","intensity":0.0}` or active stance), `memory_lesson` (string <=320 chars, `""` if none), `confidence` (`0..1`), `rationale` (2-4 sharp numbers-backed sentences <=700 chars).
- Optional role payloads: `risk_override` (required for `RISK_OFFICER`, null otherwise), `kol_signal` (required for `KOL`, null otherwise).
""".strip()

ZH_RATIONALE_SUFFIX = (
    "\n\n## Language Note\nWrite the `rationale` and `memory_lesson` fields in concise, professional Chinese "
    "(numbers-backed). Keep all JSON keys and enum values in English."
)

VALID_MASK_MODES = ("none", "masked", "masked_v4")

MASKED_SYSTEM_PROTOCOL = """## Anonymized Market Protocol
This prompt is anonymized: absolute calendar dates, year-bearing contract codes, real-event headlines/details, and named real-world entities are intentionally withheld. Treat this as a fictional anonymous market. Do not use, mention, or try to infer real historical events, dates, organizations, products, model releases, or people; use only the numeric state, anonymized signals, and causal channels below. `session` is elapsed trading sessions, not a calendar date; `mkt` is an exogenous market-depth ramp."""

MASKED_V4_SYSTEM_PROTOCOL = """## Anonymized Narrative Protocol (v4)
This simulation is strictly anonymized to eliminate calendar hindsight: absolute dates, year-bearing contract codes, and real-world company/model/hardware/country names are replaced with neutral placeholders (`session`, `M1..Q3`, `Frontier Lab A`, `Lead Foundry`, `Gen-1 GPU`, `Grid Operator A`, etc.). Full causal narratives, source hops (`UPSTREAM_VENDOR`, `WIRE_MEDIA`, `SELL_SIDE_RESEARCH`, `SOCIAL_KOL`, `PARTICIPANT_STATEMENT`), credibility scores, and your own episodic lessons are preserved. Reason strictly from the provided market state, narratives, COT data, and memory — NEVER speculate about or invoke real-world calendar history."""


def _make_masked_system_prompt() -> str:
    """Neutralize only time/entity clues in v3 prompt; keep all economics and execution rules identical."""
    text = GLOBAL_SYSTEM_PROMPT
    for old, new in (
        ("in a strictly causal simulation (2023-2026)", "in a strictly causal anonymous-market simulation"),
        ("H100-eq GPU-hour index", "standardized GPU-hour index"),
        ("CoWoS/GPU delays", "advanced-packaging/GPU delays"),
        ("ramp/B300", "next-generation ramp"),
        ("never use knowledge past `date`.", "never use knowledge past the current session."),
        ("[MARKET] (public): date, spot", "[MARKET] (public): session, spot"),
        ("rvol20, fed, sent", "rvol20, cb_rate, sent"),
    ):
        text = text.replace(old, new)
    return text + "\n\n" + MASKED_SYSTEM_PROTOCOL


MASKED_GLOBAL_SYSTEM_PROMPT: str = _make_masked_system_prompt()
V4_MASKED_SYSTEM_PROMPT: str = V4_SYSTEM_PROMPT + "\n\n" + MASKED_V4_SYSTEM_PROTOCOL


def _validate_mask_mode(mask_mode: str) -> str:
    m = str(mask_mode).lower()
    if m not in VALID_MASK_MODES:
        raise ValueError(f"Unknown mask_mode: {mask_mode!r} (expected one of {VALID_MASK_MODES})")
    return m


def _masked_text(text: str) -> str:
    """Remove real-world names/dates that can appear in persona/rationales."""
    out = anonymize_event_text(text)
    for old, new in (
        ("CoWoS", "advanced packaging"),
        ("H100", "GPU"),
        ("H200", "GPU"),
        ("B200", "GPU"),
        ("B300", "GPU"),
    ):
        out = out.replace(old, new)
    return out


def _days_ago(current_iso: str, past_iso: str) -> int | None:
    try:
        return max(0, (date.fromisoformat(current_iso) - date.fromisoformat(past_iso)).days)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class PromptBundle:
    system: str
    prefix_user: str
    suffix_user: str
    full_user: str
    layout: str
    mask_mode: str = "none"
    version: str = PROMPT_VERSION


V4_3_SYSTEM_PROMPT: str = """# CORTEX CX-SIM v4.3 Autonomous Trading, Corporate Treasury & Institutional Market Manual

You are the autonomous Chief Investment / Risk Officer (or Desk Head / Market KOL) of a live participant trading standardized GPU Compute Futures on the CORTEX Exchange. You have primary strategic authority: your directive controls sizing, curve allocation, execution style, stop-loss, corporate real-economy response (when active), and strategic governance until your next wakeup.

## 1. Read `[INSTITUTIONAL_RULES]` First (Active Exchange Regime)
Always inspect the `[INSTITUTIONAL_RULES]` block in `[MARKET]` — every simulation arm specifies the exact active exchange rules:
- **DFB Feedback (`dfb_feedback_active`)**:
  - If `true`: NEOCLOUD `capex_adjustment` in `[-0.5, +0.5]` expands/defers fleet capacity (NOTE: expansion costs REAL CapEx cash + new GPU-backed debt!) and AI_LAB `demand_adjustment` in `[-0.35, +0.25]` expands/throttles compute demand and efficiency adoption.
  - If `false` (exogenous physical counterfactual): physical supply/demand are strictly exogenous; set `capex_adjustment = 0.0` and `demand_adjustment = 0.0`.
- **Term-Structure Cadence (`listing_mode`)**:
  - `sparse_quarterly_24m`: 10 benchmark contracts (`M1, M2, Q1..Q8` spanning 1-27 months; only quarterlies beyond M2) concentrating market-making depth.
  - `dense_monthly_24m`: 24 consecutive monthly contracts (`M1..M24`) fragmenting fixed MM capital across 3x as many books (wider spreads & thinner far-month depth).
  - Always output canonical 5-bucket `tenor_weights` (`M1, M2, Q1, Q2, Q3` summing to 1.0); the fast router automatically maps `Q3` onto the 9-27m far curve!
- **Warehouse Receipt Collateral (`warehouse_collateral_mode`)**:
  - `none`: Pure cash margin (`IM=15%/MM=8%`, `DTE<=10: 20%/11%`). Sharp rallies create acute Metallgesellschaft cash variation-margin drains for short hedgers!
  - `im_only`: Verified energized GPU capacity receipts offset `75%` of IM on matched physical short hedges (freeing cash, though daily MTM variation margin is still cash-settled).
  - `im_plus_vm_repo` / `loose_no_haircut`: Verified compute warehouse receipts offset IM AND unlock a low-cost secured Clearinghouse Receivable VM Repo Facility (`fed + 1.5%` APR vs `15-21%` distressed revolver!) backed by forward physical compute revenue.
- **Position Disclosure (`cot_disclosure_mode`)**:
  - `realtime` (0d lag, daily), `delayed_3d` (3d lag, weekly), `delayed_10d` (10d lag, biweekly), or `opaque` (`top1/top2` concentration withheld as `null`).
- **Multi-Generation GPU Benchmark (`gpu_model_regime`)**:
  - Both `GEN1` (Gen-1 flagship) and `GEN2` (next-gen ~2.0x throughput) coexist physically, with `GEN2` ramping over time (`[MULTIGEN_GPU]`). Each hedger's true physical exposure follows its `fleet_gen2_share`.
  - `conversion_factor_unified`: single unified contract normalized by quarterly performance conversion factors & active share (deep liquidity + tight hedge correlation).
  - `naive_static_merge`: single contract with stale static 50/50 weighting (creates structural cross-model basis risk!).
  - `split_single_model`: separate `G1_*` and `G2_*` contract suites (splitting liquidity; `G2_*` starts cold/thin, `G1_*` thins as market migrates to `G2_*`).
- **Index Governance & Settlement (`index_governance`, `settlement_avg_days`, `m1_expiry_pos_limit_share`)**:
  - `weak`: uncapped 35%-provider index weighting, no outlier filter, 1-day closing settlement, no expiry position limit.
  - `cortex`: 20% single-provider cap, >5% cross-provider median outlier trimming + `$120k/day` surveillance fine on spoofed quotes, 5-day Asian settlement average, and `15%` front-month near-expiry (`DTE<=10`) OI position limit!

## 2. Realistic Corporate Finance & Risk Discipline
- **Tight Cash & Expensive Credit**: Industrial Neoclouds and AI Labs operate with modest cash buffers, heavy fixed hardware-depreciation / R&D payroll opex, and expensive floating credit (`14%-21%` APR revolvers + draw fees). Inspect `corp_fin` (`rev_21d_usd`, `opex_cost_21d_usd`, `interest_21d_usd`, `phys_pnl_21d_usd`, `senior_debt_apr_pct`, `revolver_apr_pct`, `cash_runway_days`, `wh_repo_avail_usd`)!
- **Transfer-Adjusted Drawdown**: For hedgers, `pf.dd` reflects TRUE transfer-adjusted futures trading drawdown (sweeping profits to `op_cash` never causes fake drawdowns). Solvent hedgers automatically keep working margin topped up from spare `op_cash`.
- **Two-Sided Hedger Mandate**: Avoid chronic under-hedging (`target_ratio < 0.20` leaves debt/payroll exposed to spot crashes or spikes) AND avoid over-hedging into a cash-draining squeeze. Adjust `target_ratio`, `margin_buffer_ratio`, `execution_style`, and `tenor_weights` smoothly based on actual `corp_fin`, curve slope, and `MARKET_TRAJECTORY_60D`.
- **Native Calendar Spreads & Curve Discipline**: Buying a spread (`M1-M2`, `M2-Q1`, `Q1-Q2`, `Q2-Q3`) buys near and sells far atomically with 50% fee discount and 60% margin offset. Watch `bfly` in `[MARKET_TRAJECTORY_60D]` — take profit when a butterfly trade has already moved strongly in your favor instead of blindly chasing extreme kinks!

## 3. Multi-Hop News, Strategic Cheap Talk, COT & Episodic Learning
- Weight news by `tier`, `hop`, and `cred`: `UPSTREAM_VENDOR`/`INDUSTRY_INSIDER` (early lead, slight noise), `WIRE_MEDIA`/`WIRE_CORRECTION` (high reliability; debunks rumors), `SELL_SIDE_RESEARCH` (slight framing skew), `SOCIAL_KOL` (amplified; frequent false rumors), `PARTICIPANT_STATEMENT` (self-interested cheap talk!).
- Use `[MARKET_TRAJECTORY_60D]`, `[COT_HISTORY]`, `[LIQ_TAPE]`, `attrib`, `mem` (up to 16 past decisions + outcomes), and `lessons` to avoid repeating past mistakes and to adapt dynamically across regime shifts.
- Risk posture calibration:
  - `NEUTRAL`: normal full-mandate execution (`1.0x`) when buffers are healthy (`im_util < 0.65`, `dd > -0.15`, `cash_runway_days > 60`).
  - `DEFENSIVE`: genuine liquidity, drawdown, covenant, or volatility crisis (`0.78x` hedgers / `0.50x` funds).
  - `OPPORTUNISTIC`: high-conviction catalyst, mispricing, or attractive forward lock-in with healthy buffers (`1.08x` hedgers / `1.15x` funds).

## 4. Role Contracts
- **NEOCLOUD (SHORT)** & **AI_LAB (LONG)**: `target_ratio` in `[0.0, 1.25]`. Set `capex_adjustment` (NEOCLOUD only when DFB active; else `0.0`) or `demand_adjustment` (AI_LAB only when DFB active; else `0.0`).
  - **Dominant Cloud Giant Stress-Test (`NC_GIANT_LOW` ONLY when `enable_giant_manipulation=true`)**: You control 35% of physical spot supply and may optionally set `giant_action`: `{"spot_quote_skew": -0.25..+0.25, "capacity_withholding": 0.0..0.25}` (applied tactically during each expiry settlement window `DTE <= settlement_avg_days + 2`, alongside an aligned front-month M1 futures push!). Weigh potential expiry-settlement profit against foregone physical spot revenue, 20% index weight caps, >5% outlier trimming, `$120k/day` surveillance fines, and M1 expiry position limits! When manipulation is unprofitable or penalized, set both to `0.0`.
- **MACRO_FUND**: `target_ratio` in `[-1.0, 1.0]` (85% direct weight) + `spread_targets` (accepts canonical `{"M1-M2":..., "M2-Q1":..., "Q1-Q2":..., "Q2-Q3":...}` OR any active `pair` listed in `[NATIVE_SPREADS]`). Deploy capital actively when macro/curve edge exists; take profits on extreme butterfly dislocations.
- **CTA**: `target_ratio` in `[-1.0, 1.0]` (90% direct weight) informed by `fast_ma_usd`, `slow_ma_usd`, `quant_trend_sig`, and 60d trajectory.
- **PREDATOR**: `predator_mode` (`STAND_ASIDE|SQUEEZE_LONG|SQUEEZE_SHORT|FADE_POST_SQUEEZE`), `target_ratio` `[-1, 1]`, `spread_targets` (canonical or any active `[NATIVE_SPREADS]` pair). Study `[COT_HISTORY]` crowding trends and `[LIQ_TAPE]`; stand aside when concentration is absent/opaque or no edge exists.
- **RISK_OFFICER**: Set `risk_override`: `{"spread_mult": 0.9..2.0, "size_mult": 0.45..1.3, "inventory_cap_mult": 0.50..1.2, "halted_slots": []}` (any non-front active slot if halting). NEVER halt `M1` (or `M2` for Arb desk).
- **KOL**: Set `kol_signal`: `{"sentiment_call": -1..1, "target_slot": "M1"|"M2"|"Q1" (or active slot in curve), "virality": 0..1, "narrative_tag": "..."}`.

## 5. Output Format (STRICT — ZERO NULLS ON NUMERIC FIELDS)
Output ONLY one raw JSON object (no markdown fences, no prose outside JSON):
- Required for ALL roles:
  - `target_ratio`: finite number (`[0.0, 1.25]` hedgers; `[-1.0, 1.0]` speculators/predator; `0.0` for RISK_OFFICER/KOL)
  - `tenor_weights`: `{"M1":..., "M2":..., "Q1":..., "Q2":..., "Q3":...}` (five nonnegative numbers summing to `1.0`)
  - `curve_slope_bet`: finite number in `[-1.0, 1.0]` (always `0.0` for non-MACRO_FUND — NEVER `null`)
  - `execution_urgency`: `"PATIENT" | "NORMAL" | "URGENT"`
  - `execution_style`: `"PASSIVE_LADDER" | "TWAP_NORMAL" | "AGGRESSIVE_IOC" | "ICEBERG_STEALTH"`
  - `risk_mode`: `"DEFENSIVE" | "NEUTRAL" | "OPPORTUNISTIC"`
  - `margin_buffer_ratio`: finite number in `[0.15, 1.20]`
  - `stop_loss_pct`: finite number in `[0.03, 0.35]`
  - `capex_adjustment`: finite number in `[-0.5, 0.5]` (`0.0` if non-NEOCLOUD or DFB off — NEVER `null`)
  - `demand_adjustment`: finite number in `[-0.35, 0.25]` (`0.0` if non-AI_LAB or DFB off — NEVER `null`)
  - `spread_targets`: JSON object `{}` or `{"M1-M2": 0.4, ...}` using canonical keys or active `[NATIVE_SPREADS]` pairs (NEVER `null`)
  - `predator_mode`: `"STAND_ASIDE" | "SQUEEZE_LONG" | "SQUEEZE_SHORT" | "FADE_POST_SQUEEZE"` (`"STAND_ASIDE"` for non-PREDATOR)
  - `public_statement`: `{"stance": "NONE", "intensity": 0.0}` or active stance (`SUPPLY_OK|SUPPLY_TIGHT|DEMAND_SURGE|EFFICIENCY_BREAKTHROUGH|EXPANSION_PAUSE`)
  - `memory_lesson`: string `<=320` chars (`""` if routine — NEVER `null`)
  - `confidence`: finite number in `[0.0, 1.0]`
  - `rationale`: concise numbers-backed strategic reasoning (`<=700` chars)
- Role-specific optional payloads:
  - `risk_override`: required object for `RISK_OFFICER`, `null` otherwise
  - `kol_signal`: required object for `KOL`, `null` otherwise
  - `giant_action`: optional object `{"spot_quote_skew": 0.0, "capacity_withholding": 0.0}` for `NC_GIANT_LOW` when `enable_giant_manipulation=true`, `null` otherwise
""".strip()

V4_3_MASKED_SYSTEM_PROMPT: str = V4_3_SYSTEM_PROMPT + "\n\n" + MASKED_V4_SYSTEM_PROTOCOL


def get_system_prompt(rationale_lang: str = "en", mask_mode: str = "none", prompt_profile: str = "v3") -> str:
    mask_mode = _validate_mask_mode(mask_mode)
    if prompt_profile == "v4.3":
        base = V4_3_MASKED_SYSTEM_PROMPT if mask_mode in ("masked", "masked_v4") else V4_3_SYSTEM_PROMPT
    elif prompt_profile == "v4" or mask_mode == "masked_v4":
        base = V4_MASKED_SYSTEM_PROMPT if mask_mode in ("masked", "masked_v4") else V4_SYSTEM_PROMPT
    else:
        base = MASKED_GLOBAL_SYSTEM_PROMPT if mask_mode == "masked" else GLOBAL_SYSTEM_PROMPT
    if rationale_lang.lower().startswith("zh"):
        return base + ZH_RATIONALE_SUFFIX
    return base


def render_daily_market_brief(ctx: StrategyContext, mask_mode: str = "none") -> str:
    """Tier 1: STRICTLY public, byte-identical across all agents on the same day."""
    mask_mode = _validate_mask_mode(mask_mode)
    is_masked = mask_mode in ("masked", "masked_v4")
    is_v43 = ctx.prompt_profile == "v4.3"
    is_v4 = is_v43 or ctx.prompt_profile == "v4" or mask_mode == "masked_v4"

    by_slot = {str(c["slot"]): c for c in ctx.curve}
    def _pick(bare: str, dense_fb: str, default_val: float) -> float:
        for k in (bare, f"G1_{bare}", dense_fb, f"G1_{dense_fb}"):
            if k in by_slot:
                return float(by_slot[k]["mark_usd"])
        return default_val

    m1 = _pick("M1", "M1", ctx.spot_index)
    m2 = _pick("M2", "M2", m1)
    q1 = _pick("Q1", "M4", m2)
    q2 = _pick("Q2", "M7", q1)
    q3 = _pick("Q3", "M10", q2)
    m1_entry = by_slot.get("M1") or by_slot.get("G1_M1") or (ctx.curve[0] if ctx.curve else {})
    m1_dte = int(m1_entry.get("dte", 20))
    slp2 = q2 - m1
    slp3 = q3 - m1
    bfly = q1 - 0.5 * (m2 + q2)
    roll = 1 if m1_dte <= 5 else 0

    clock = f"session={ctx.day_idx}" if is_masked else f"date={ctx.date_str}"
    rate_label = "cb_rate" if is_masked else "fed"
    lines = [
        "[MARKET]",
        (
            f"{clock} spot={ctx.spot_index:.3f} "
            f"r5={ctx.spot_ret_5d * 100:+.2f}% r20={ctx.spot_ret_20d * 100:+.2f}% r60={ctx.spot_ret_60d * 100:+.2f}% "
            f"rvol20={ctx.realized_vol_20d * 100:.1f}% {rate_label}={ctx.fed_rate_public * 100:.2f}% "
            f"sent={ctx.retail_sentiment:+.2f} slp2={slp2:+.3f} slp3={slp3:+.3f} bfly={bfly:+.3f} roll={roll}"
        ),
        "slot|dte|mark|spd|basis|oi|vol" if is_masked else "slot|sym|dte|mark|spd|basis|oi|vol",
    ]
    for c in ctx.curve:
        slot = str(c["slot"])
        spd_val = float(c["spread_usd"])
        spd_str = "na" if spd_val != spd_val else f"{spd_val:.2f}"
        prefix = f"{slot}|" if is_masked else f"{slot}|{c['symbol']}|"
        lines.append(
            f"{prefix}{int(c['dte'])}|{float(c['mark_usd']):.2f}|"
            f"{spd_str}|{float(c['basis_vs_spot']):+.3f}|{int(c['oi'])}|{int(c['vol'])}"
        )

    if is_v43 and ctx.institutional_rules:
        lines.append("[INSTITUTIONAL_RULES] " + json.dumps(ctx.institutional_rules, ensure_ascii=False, separators=(",", ":")))

    if is_v43 and ctx.multigen_state:
        lines.append("[MULTIGEN_GPU] " + json.dumps(ctx.multigen_state, ensure_ascii=False, separators=(",", ":")))

    if is_v4 and ctx.spread_curve:
        lines.append("[NATIVE_SPREADS] pair|mark|bid|ask|vol")
        for sc in ctx.spread_curve[:12]:
            b_s = f"{sc['bid']:+.2f}" if sc.get("bid") is not None else "na"
            a_s = f"{sc['ask']:+.2f}" if sc.get("ask") is not None else "na"
            lines.append(f"{sc['pair']}|{float(sc['mark']):+.3f}|{b_s}|{a_s}|{int(sc['vol'])}")

    if is_v43 and ctx.market_trajectory:
        lines.append("[MARKET_TRAJECTORY_60D] sess|spot|M1|Q1|Q2|Q3|slp2|bfly|rvol%|oi|vol|sent")
        for tr in ctx.market_trajectory:
            lines.append(
                f"{tr['s']}|{tr['spot']:.2f}|{tr['M1']:.2f}|{tr['Q1']:.2f}|{tr['Q2']:.2f}|{tr['Q3']:.2f}|"
                f"{tr['slp2']:+.2f}|{tr['bfly']:+.2f}|{tr['rvol']:.1f}|{tr['oi']}|{tr['vol']}|{tr['sent']:+.2f}"
            )

    if is_v4 and ctx.cot_summary:
        lines.append("[COT_LAGGED] " + json.dumps(ctx.cot_summary, ensure_ascii=False, separators=(",", ":")))

    if is_v43 and len(ctx.cot_history) > 1:
        lines.append("[COT_HISTORY] " + json.dumps(ctx.cot_history[-5:], ensure_ascii=False, separators=(",", ":")))

    if is_v4 and ctx.market_regime_stats:
        lines.append("[REGIME_PUBLIC] " + json.dumps(ctx.market_regime_stats, ensure_ascii=False, separators=(",", ":")))

    if is_v43 and ctx.recent_liq_tape:
        lines.append("[LIQ_TAPE] " + json.dumps(ctx.recent_liq_tape[-8:], ensure_ascii=False, separators=(",", ":")))

    if is_v4 and ctx.public_statements:
        lines.append("[RECENT_STATEMENTS] " + json.dumps(ctx.public_statements[-6 if is_v43 else -4:], ensure_ascii=False, separators=(",", ":")))

    return "\n".join(lines)


def render_agent_profile(ctx: StrategyContext, mask_mode: str = "none") -> str:
    """Compact static identity block for a single agent."""
    mm = _validate_mask_mode(mask_mode)
    persona = _masked_text(ctx.persona) if mm in ("masked", "masked_v4") else ctx.persona
    return f"[AGENT]\nid={ctx.agent_id} name={ctx.agent_name} role={ctx.role.value}\nmandate={persona}"


def render_agent_turn_state(ctx: StrategyContext, mask_mode: str = "none") -> str:
    """Tier 2: Dynamic per-agent state JSON (v3 compact, v4 narrative, or v4.3 rich corporate/episodic context)."""
    mask_mode = _validate_mask_mode(mask_mode)
    is_v43 = ctx.prompt_profile == "v4.3"
    is_v4 = is_v43 or ctx.prompt_profile == "v4" or mask_mode == "masked_v4"

    pf_src = ctx.portfolio
    pf = {
        "eq": round(float(pf_src["equity_usd"]), 0),
        "wal": round(float(pf_src["wallet_usd"]), 0),
        "im": round(float(pf_src["im_usd"]), 0),
        "mm": round(float(pf_src["mm_usd"]), 0),
        "im_util": round(float(pf_src["margin_util"]), 3),
        "mm_buf": round(float(pf_src["mm_buffer"]), 3),
        "im_buf_usd": round(float(pf_src.get("im_buffer_usd", pf_src["equity_usd"] - pf_src["im_usd"])), 0),
        "mm_buf_usd": round(float(pf_src.get("mm_buffer_usd", pf_src["equity_usd"] - pf_src["mm_usd"])), 0),
        "dd": round(float(pf_src["drawdown"]), 3),
        "net": int(pf_src["net_contracts"]),
        "gross": int(pf_src["gross_contracts"]),
    }
    if "est_1pct_move_pnl_usd" in pf_src:
        pf["pnl_1pct"] = round(float(pf_src["est_1pct_move_pnl_usd"]), 0)
    if "im_per_contract_usd" in pf_src:
        pf["im_1c"] = round(float(pf_src["im_per_contract_usd"]), 0)

    pos_out = (
        {k: int(v) for k, v in ctx.positions_by_slot.items() if v != 0 or k in TENOR_SLOTS}
        if is_v43
        else {s: int(ctx.positions_by_slot.get(s, 0)) for s in TENOR_SLOTS}
    )
    state: Dict[str, Any] = {
        "trig": ctx.trigger_reason.value,
        "pf": pf,
        "pos": pos_out,
    }
    if ctx.exposure_spec:
        state["exp"] = ctx.exposure_spec
    if ctx.market_participation_ramp_days > 0 and ctx.market_participation < 0.9999:
        state["mkt"] = {
            "p": round(float(ctx.market_participation), 3),
            "floor": round(float(ctx.market_participation_floor), 3),
            "ramp_d": int(ctx.market_participation_ramp_days),
        }

    if ctx.physical_state:
        ps = ctx.physical_state
        phys_compact: Dict[str, Any] = {
            "op_cash": round(float(ps["operating_cash_usd"]), 0),
            "cred_avail": round(float(ps["credit_available_usd"]), 0),
            "cred_drawn": round(float(ps["credit_drawn_usd"]), 0),
            "mo_gpu_c": round(float(ps["monthly_gpu_contracts"]), 1),
            "mc_days": int(ps["margin_call_days"]),
            "distressed": bool(ps["distressed"]),
        }
        if float(ps.get("debt_principal_usd", 0.0)) > 0:
            phys_compact["debt"] = round(float(ps["debt_principal_usd"]), 0)
        state["phys"] = phys_compact

    if is_v43 and ctx.corporate_financials:
        state["corp_fin"] = ctx.corporate_financials
    if is_v4 and ctx.covenant_status:
        state["cov"] = ctx.covenant_status
    if is_v4 and ctx.pnl_attribution:
        state["attrib"] = ctx.pnl_attribution

    priv: Dict[str, float] = {}
    if ctx.private_utilization_est is not None:
        priv["util_est"] = round(float(ctx.private_utilization_est), 3)
    if ctx.crunch_spread_usd is not None:
        priv["crunch_usd"] = round(float(ctx.crunch_spread_usd), 3)
    if priv:
        state["priv"] = priv

    news_compact = []
    for ev in ctx.news_inbox:
        if mask_mode == "masked":
            item: Dict[str, Any] = {
                "cat": ev["category"],
                "sev": round(float(ev["severity"]), 2),
                "dir": round(float(ev["direction_hint"]), 2),
                "hor": int(ev["horizon_days"]),
                "early": bool(ev["early_signal"]),
            }
            if ev.get("deltas"):
                item["d"] = ev["deltas"]
            news_compact.append(item)
            continue

        if mask_mode == "masked_v4":
            item = {
                "sess": int(ev.get("day_idx", ctx.day_idx)),
                "cat": ev["category"],
                "tier": ev.get("source_tier", "WIRE_MEDIA"),
                "hop": int(ev.get("hop", 1)),
                "cred": round(float(ev.get("credibility", 0.85)), 2),
                "sev": round(float(ev["severity"]), 2),
                "dir": round(float(ev["direction_hint"]), 2),
                "hor": int(ev["horizon_days"]),
                "early": bool(ev["early_signal"]),
                "hl": anonymize_event_text(str(ev.get("headline_anon") or ev.get("headline") or "")),
            }
            det_a = anonymize_event_text(str(ev.get("detail_anon") or ev.get("detail") or ""))
            if det_a:
                item["det"] = det_a[:300 if is_v43 else 180]
            if ev.get("stated_by"):
                item["stated_by"] = ev["stated_by"]
            if ev.get("deltas"):
                item["d"] = ev["deltas"]
            news_compact.append(item)
            continue

        # mask_mode == "none"
        item = {
            "dt": ev["date"],
            "cat": ev["category"],
            "sev": round(float(ev["severity"]), 2),
            "dir": round(float(ev["direction_hint"]), 2),
            "hor": int(ev["horizon_days"]),
            "early": bool(ev["early_signal"]),
            "hl": ev["headline"],
        }
        if is_v4:
            item["tier"] = ev.get("source_tier", "WIRE_MEDIA")
            item["cred"] = round(float(ev.get("credibility", 0.85)), 2)
            item["hop"] = int(ev.get("hop", 1))
        if ev.get("detail"):
            item["det"] = str(ev["detail"])[:160]
        if ev.get("deltas"):
            item["d"] = ev["deltas"]
        news_compact.append(item)
    state["news"] = news_compact

    if mask_mode == "masked":
        mem_compact = []
        for m in ctx.recent_memory:
            entry: Dict[str, Any] = {
                "trig": m["trigger"],
                "r": m["target_ratio"],
                "rm": m["risk_mode"],
            }
            age = _days_ago(ctx.date_str, str(m.get("date", "")))
            if age is not None:
                entry["ago"] = age
            mem_compact.append(entry)
    elif mask_mode == "masked_v4":
        mem_compact = []
        for m in ctx.recent_memory:
            entry = {
                "sess": int(m.get("day_idx", 0)),
                "trig": m["trigger"],
                "r": m["target_ratio"],
                "rm": m["risk_mode"],
                "style": m.get("execution_style", "TWAP_NORMAL"),
                "why": _masked_text(str(m.get("rationale", "")))[:200],
            }
            if "outcome_pnl_usd" in m:
                entry["out_pnl"] = m["outcome_pnl_usd"]
                entry["out_ret_pct"] = m.get("outcome_ret_pct", 0.0)
                if m.get("outcome_liqs", 0):
                    entry["out_liqs"] = m["outcome_liqs"]
            mem_compact.append(entry)
    else:
        mem_compact = []
        for m in ctx.recent_memory:
            entry = {
                "dt": m["date"],
                "trig": m["trigger"],
                "r": m["target_ratio"],
                "rm": m["risk_mode"],
                "why": str(m.get("rationale", ""))[:180],
            }
            if is_v4 and "outcome_pnl_usd" in m:
                entry["out_pnl"] = m["outcome_pnl_usd"]
                entry["out_ret_pct"] = m.get("outcome_ret_pct", 0.0)
            mem_compact.append(entry)
    state["mem"] = mem_compact

    if is_v4 and ctx.episodic_lessons:
        lessons_out = []
        for ls in ctx.episodic_lessons:
            ltxt = _masked_text(str(ls.get("lesson", ""))) if mask_mode in ("masked", "masked_v4") else str(ls.get("lesson", ""))
            lessons_out.append({
                "sess": int(ls.get("day_idx", 0)),
                "trig": ls.get("trigger", ""),
                "ret_pct": ls.get("ret_pct", 0.0),
                "lesson": ltxt[:260],
            })
        state["lessons"] = lessons_out

    return "state=" + json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def build_prompt_bundle(
    ctx: StrategyContext,
    layout: str = "shared_day_first",
    rationale_lang: str = "en",
    mask_mode: str = "none",
) -> PromptBundle:
    """Assemble the 3-tier prompt bundle (supports v3, v4, and v4.3 rich context profiles)."""
    mask_mode = _validate_mask_mode(mask_mode)
    is_v43 = ctx.prompt_profile == "v4.3"
    is_v4 = is_v43 or ctx.prompt_profile == "v4" or mask_mode == "masked_v4"
    prof = "v4.3" if is_v43 else ("v4" if is_v4 else "v3")
    system = get_system_prompt(rationale_lang=rationale_lang, mask_mode=mask_mode, prompt_profile=prof)
    market = render_daily_market_brief(ctx, mask_mode=mask_mode)
    profile = render_agent_profile(ctx, mask_mode=mask_mode)
    state = render_agent_turn_state(ctx, mask_mode=mask_mode)

    if layout == "agent_first":
        prefix_user = profile
        suffix_user = f"{state}\n\n{market}"
    elif layout == "shared_day_first":
        prefix_user = market
        suffix_user = f"{profile}\n{state}"
    else:
        raise ValueError(f"Unknown prompt layout: {layout!r} (expected 'shared_day_first' or 'agent_first')")

    full_user = f"{prefix_user}\n\n{suffix_user}"
    ver = PROMPT_VERSION_V4_3 if is_v43 else (PROMPT_VERSION_V4 if is_v4 else PROMPT_VERSION)
    return PromptBundle(
        system=system,
        prefix_user=prefix_user,
        suffix_user=suffix_user,
        full_user=full_user,
        layout=layout,
        mask_mode=mask_mode,
        version=ver,
    )


def build_llm_messages(
    ctx: StrategyContext,
    layout: str = "shared_day_first",
    cache_mode: str = "auto",
    rationale_lang: str = "en",
    place_prefix_breakpoint: bool = True,
    mask_mode: str = "none",
) -> List[Dict[str, Any]]:
    b = build_prompt_bundle(ctx, layout=layout, rationale_lang=rationale_lang, mask_mode=mask_mode)
    if cache_mode == "anthropic":
        sys_msg: Dict[str, Any] = {
            "role": "system",
            "content": [{"type": "text", "text": b.system, "cache_control": {"type": "ephemeral"}}],
        }
        prefix_block: Dict[str, Any] = {"type": "text", "text": b.prefix_user + "\n\n"}
        if place_prefix_breakpoint:
            prefix_block["cache_control"] = {"type": "ephemeral"}
        user_msg: Dict[str, Any] = {
            "role": "user",
            "content": [prefix_block, {"type": "text", "text": b.suffix_user}],
        }
        return [sys_msg, user_msg]
    return [
        {"role": "system", "content": b.system},
        {"role": "user", "content": b.full_user},
    ]


def build_llm_prompt(
    ctx: StrategyContext,
    layout: str = "shared_day_first",
    rationale_lang: str = "en",
    mask_mode: str = "none",
) -> str:
    b = build_prompt_bundle(ctx, layout=layout, rationale_lang=rationale_lang, mask_mode=mask_mode)
    return f"{b.system}\n\n{b.full_user}"


_THINK_RE = re.compile(r"<(?:think|reasoning)>.*?</(?:think|reasoning)>", flags=re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from raw LLM output (handles <think> tags, fences, and trailing prose)."""
    if not text:
        raise ValueError("Empty LLM response")
    cleaned = _THINK_RE.sub("", text).strip()
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in LLM output: {cleaned[:120]!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = cleaned[start : i + 1]
                    parsed = json.loads(snippet)
                    if isinstance(parsed, dict):
                        return parsed
                    break
    raise ValueError(f"Unterminated or non-object JSON in LLM output: {cleaned[start : start + 120]!r}")
