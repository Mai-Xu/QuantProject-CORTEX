"""Asymmetric, delayed, multi-hop, noisy, rumor & cheap-talk information propagation bus (v3 + v4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..calendar import TradingCalendar
from ..types import AgentRole, EventCategory, PerceivedEvent
from .events import WorldEvent, anonymize_event_text


@dataclass
class InfoChannel:
    agent_id: str
    role: AgentRole
    base_lag_days: int
    lag_by_category: Dict[EventCategory, int]
    noise_std: float
    bias: float                       # additive optimistic/pessimistic directional bias
    rumor_susceptibility: float       # probability of acting on a rumor as real
    attention: Dict[EventCategory, float]  # scaling factor on perceived severity/direction


def make_channel(agent_id: str, role: AgentRole, rng: np.random.Generator, symmetric: bool = False) -> InfoChannel:
    if symmetric:
        return InfoChannel(
            agent_id=agent_id,
            role=role,
            base_lag_days=0,
            lag_by_category={},
            noise_std=0.0,
            bias=0.0,
            rumor_susceptibility=0.0,
            attention={c: 1.0 for c in EventCategory},
        )

    if role is AgentRole.NEOCLOUD:
        return InfoChannel(
            agent_id=agent_id,
            role=role,
            base_lag_days=1,
            lag_by_category={
                EventCategory.GPU_SUPPLY: int(rng.integers(-5, -1)),
                EventCategory.POWER_GRID: int(rng.integers(-4, 0)),
                EventCategory.COMMODITY_COPPER: int(rng.integers(-3, 1)),
                EventCategory.FINANCING_CREDIT: int(rng.integers(-2, 1)),
                EventCategory.MACRO_RATE: 0,
            },
            noise_std=0.14,
            bias=0.02,
            rumor_susceptibility=0.10,
            attention={
                EventCategory.GPU_SUPPLY: 1.15,
                EventCategory.POWER_GRID: 1.15,
                EventCategory.COMMODITY_COPPER: 1.05,
                EventCategory.FINANCING_CREDIT: 1.15,
                EventCategory.ALGO_EFFICIENCY: 0.85,
            },
        )
    if role is AgentRole.AI_LAB:
        return InfoChannel(
            agent_id=agent_id,
            role=role,
            base_lag_days=1,
            lag_by_category={
                EventCategory.AI_RELEASE: int(rng.integers(-3, 0)),
                EventCategory.ALGO_EFFICIENCY: int(rng.integers(-3, 0)),
                EventCategory.API_PRICING: int(rng.integers(-2, 1)),
                EventCategory.GPU_SUPPLY: int(rng.integers(0, 3)),
                EventCategory.COMMODITY_COPPER: int(rng.integers(1, 4)),
                EventCategory.MACRO_RATE: 0,
            },
            noise_std=0.14,
            bias=0.03,
            rumor_susceptibility=0.10,
            attention={
                EventCategory.AI_RELEASE: 1.15,
                EventCategory.ALGO_EFFICIENCY: 1.15,
                EventCategory.API_PRICING: 1.20,
                EventCategory.COMMODITY_COPPER: 0.70,
            },
        )
    if role in (AgentRole.MACRO_FUND, AgentRole.CTA, AgentRole.PREDATOR):
        return InfoChannel(
            agent_id=agent_id,
            role=role,
            base_lag_days=0,
            lag_by_category={
                EventCategory.MACRO_RATE: 0,
                EventCategory.COMMODITY_COPPER: 0,
                EventCategory.REGULATION_EXPORT: 0,
                EventCategory.POWER_GRID: int(rng.integers(-1, 2)),
                EventCategory.GPU_SUPPLY: int(rng.integers(-1, 2)),
            },
            noise_std=0.11,
            bias=0.0,
            rumor_susceptibility=0.08,
            attention={
                EventCategory.MACRO_RATE: 1.20,
                EventCategory.COMMODITY_COPPER: 1.15,
                EventCategory.POWER_GRID: 1.10,
                EventCategory.GPU_SUPPLY: 1.05,
                EventCategory.ALGO_EFFICIENCY: 1.10,
            },
        )
    if role in (AgentRole.ARBITRAGEUR, AgentRole.MARKET_MAKER, AgentRole.RISK_OFFICER):
        return InfoChannel(
            agent_id=agent_id,
            role=role,
            base_lag_days=1,
            lag_by_category={EventCategory.MACRO_RATE: 0},
            noise_std=0.20,
            bias=0.0,
            rumor_susceptibility=0.05,
            attention={c: 0.7 for c in EventCategory},
        )
    if role is AgentRole.KOL:
        # Retail KOLs watch public wires & rumors fast, sensationalize narratives, ignore slow copper/credit
        return InfoChannel(
            agent_id=agent_id,
            role=role,
            base_lag_days=1,
            lag_by_category={
                EventCategory.AI_RELEASE: 0,
                EventCategory.ALGO_EFFICIENCY: 0,
                EventCategory.API_PRICING: 0,
                EventCategory.NOISE_RUMOR: 0,
                EventCategory.POWER_GRID: 1,
                EventCategory.COMMODITY_COPPER: 4,
            },
            noise_std=0.30,
            bias=float(rng.normal(0.0, 0.15)),
            rumor_susceptibility=0.85,
            attention={
                EventCategory.AI_RELEASE: 1.45,
                EventCategory.ALGO_EFFICIENCY: 1.50,
                EventCategory.NOISE_RUMOR: 1.40,
                EventCategory.API_PRICING: 1.30,
                EventCategory.COMMODITY_COPPER: 0.25,
            },
        )
    # RETAIL / NOISE
    return InfoChannel(
        agent_id=agent_id,
        role=role,
        base_lag_days=int(rng.integers(1, 7)),
        lag_by_category={
            EventCategory.AI_RELEASE: int(rng.integers(0, 3)),
            EventCategory.ALGO_EFFICIENCY: int(rng.integers(0, 4)),
            EventCategory.NOISE_RUMOR: int(rng.integers(0, 2)),
            EventCategory.COMMODITY_COPPER: int(rng.integers(4, 11)),
            EventCategory.POWER_GRID: int(rng.integers(3, 9)),
            EventCategory.MACRO_RATE: int(rng.integers(1, 4)),
        },
        noise_std=0.42,
        bias=float(rng.normal(0.0, 0.12)),
        rumor_susceptibility=float(rng.uniform(0.45, 0.90)),
        attention={
            EventCategory.AI_RELEASE: 1.45,
            EventCategory.ALGO_EFFICIENCY: 1.50,
            EventCategory.NOISE_RUMOR: 1.40,
            EventCategory.COMMODITY_COPPER: 0.18,
            EventCategory.POWER_GRID: 0.35,
            EventCategory.FINANCING_CREDIT: 0.30,
        },
    )


_CHEAP_TALK_TEMPLATES: Dict[str, Tuple[float, str, str]] = {
    "SUPPLY_OK": (
        -0.45,
        "Operator statement: cluster deliveries & energization running on schedule",
        "Industry participant issues public reassurance claiming ample spare capacity and normal hardware delivery cadence.",
    ),
    "SUPPLY_TIGHT": (
        0.50,
        "Operator statement: severe power & hardware bottlenecks tightening spot slots",
        "Industry participant warns that rack energization delays and full bookings are constraining near-term availability.",
    ),
    "DEMAND_SURGE": (
        0.55,
        "Lab statement: flagship training & agent workloads accelerating compute demand",
        "Major compute tenant signals aggressive multi-quarter cluster expansion ahead of upcoming workload launches.",
    ),
    "EFFICIENCY_BREAKTHROUGH": (
        -0.60,
        "Lab statement: new architecture & distillation cut required GPU-hours dramatically",
        "Major compute tenant touts internal efficiency gains implying sharply lower marginal GPU demand over coming quarters.",
    ),
    "EXPANSION_PAUSE": (
        0.35,
        "Operator statement: disciplined CapEx slowdown amid financing cost pressures",
        "Cloud operator signals deferral of uncommitted cluster orders until forward pricing and credit spreads stabilize.",
    ),
}


@dataclass
class _PendingStatementEval:
    eval_day: int
    speaker_id: str
    stated_dir: float
    spot_at_statement: float


class InfoBus:
    """Delivers events to each agent strictly according to its asymmetric, causal, multi-hop InfoChannel."""

    def __init__(
        self,
        calendar: TradingCalendar,
        events: List[WorldEvent],
        seed: int = 123,
        symmetric: bool = False,
        enable_multihop: bool = False,
    ) -> None:
        self.calendar = calendar
        self.events = events
        self.rng = np.random.default_rng(seed)
        self.symmetric = symmetric
        self.enable_multihop = enable_multihop
        self.channels: Dict[str, InfoChannel] = {}
        self._schedule: Dict[int, List[Tuple[str, PerceivedEvent]]] = {}
        self._rumor_dir: Dict[str, float] = {}
        for ev in events:
            if ev.is_rumor:
                hl = ev.headline.lower()
                if any(k in hl for k in ("cancel", "speedup", "abandon", "default", "moratorium")):
                    self._rumor_dir[ev.event_id] = -0.68
                else:
                    self._rumor_dir[ev.event_id] = 0.68
        self.public_fed_rate: float = 0.0433
        self._fed_updates: Dict[int, float] = {}
        for ev in events:
            if ev.fed_bps != 0.0 and not ev.is_rumor:
                self._fed_updates[ev.public_day] = self._fed_updates.get(ev.public_day, 0.0) + ev.fed_bps / 10_000.0
        self.retail_sentiment: float = 0.15
        self.kol_sentiment: float = 0.0
        self.kol_target_slot: str = "M1"
        self.lead_lag_records: List[Tuple[str, str, int, bool]] = []
        self.recent_public_statements: List[Dict[str, Any]] = []
        self._pending_stmt_evals: List[_PendingStatementEval] = []
        self._cheap_talk_seq: int = 0
        # Role-local numbers follow first publication order, independent of
        # process hash randomization. Distinct speakers never share a label.
        self._speaker_numbers: Dict[AgentRole, Dict[str, int]] = {}
        self._pending_public_statements: Dict[int, List[Dict[str, Any]]] = {}

    def _source_hop_meta(self, role: AgentRole, ev: WorldEvent, is_early: bool, delay: int) -> Tuple[str, int, float, str]:
        """Return (source_tier, hop_count, credibility, framing_prefix)."""
        if not self.enable_multihop or self.symmetric:
            return ("UPSTREAM_VENDOR" if is_early else "WIRE_MEDIA"), (0 if is_early else 1), (0.85 if not ev.is_rumor else 0.35), ""
        if ev.is_rumor:
            return "SOCIAL_KOL", 3, 0.25, "[Unverified Social/KOL Rumor] "
        if is_early:
            tier = "UPSTREAM_VENDOR" if ev.category in (EventCategory.GPU_SUPPLY, EventCategory.POWER_GRID, EventCategory.COMMODITY_COPPER) else "INDUSTRY_INSIDER"
            return tier, 0, 0.82, "[Early Channel Check] "
        if role in (AgentRole.MACRO_FUND, AgentRole.CTA, AgentRole.PREDATOR) and delay >= 1:
            return "SELL_SIDE_RESEARCH", 2, 0.74, "[Sell-Side Research Note] "
        if role in (AgentRole.RETAIL, AgentRole.KOL):
            return "SOCIAL_KOL", 3, 0.42, "[Amplified Media/KOL Feed] "
        return "WIRE_MEDIA", 1, 0.90, ""

    def register_agent(self, agent_id: str, role: AgentRole) -> InfoChannel:
        ch = make_channel(agent_id, role, self.rng, symmetric=self.symmetric)
        self.channels[agent_id] = ch
        for ev in self.events:
            if ev.is_rumor and self.symmetric:
                continue
            if ev.is_rumor and float(self.rng.random()) > ch.rumor_susceptibility:
                continue
            rel_lag = ch.lag_by_category.get(ev.category, ch.base_lag_days)
            if self.symmetric:
                recv_day = ev.public_day
                is_early = False
            else:
                recv_day = max(ev.occur_day, ev.public_day + rel_lag)
                is_early = recv_day < ev.public_day
            if recv_day >= self.calendar.num_days:
                continue

            att = ch.attention.get(ev.category, 1.0)
            base_dir = self._rumor_dir[ev.event_id] if ev.is_rumor else ev.true_direction
            # Multi-hop narrative distortion: social/KOL hop amplifies sensationalism; sell-side adds mild framing skew
            tier, hop, cred, prefix = self._source_hop_meta(role, ev, is_early, recv_day - ev.public_day)
            hop_amp = 1.35 if (self.enable_multihop and tier == "SOCIAL_KOL") else (1.10 if (self.enable_multihop and tier == "SELL_SIDE_RESEARCH") else 1.0)

            noise = float(self.rng.normal(0.0, ch.noise_std)) if ch.noise_std > 0 else 0.0
            perc_dir = float(max(-1.0, min(1.0, base_dir * att * hop_amp + ch.bias + noise)))
            perc_sev = float(max(0.05, min(1.0, ev.severity * att * (1.0 + 0.3 * abs(noise)))))

            def jitter(val: float) -> float:
                if val == 0.0 or ch.noise_std == 0.0:
                    return val
                return float(val * max(0.2, 1.0 + self.rng.normal(0.0, ch.noise_std)))

            hl_anon = anonymize_event_text(ev.headline)
            det_anon = anonymize_event_text(ev.detail)
            pe = PerceivedEvent(
                event_id=ev.event_id,
                day_received=recv_day,
                date_str=self.calendar.date_str(recv_day),
                category=ev.category,
                headline=ev.headline,
                detail=(prefix + ev.detail) if prefix else (ev.detail if not is_early else f"[Channel Check / Early Signal] {ev.detail}"),
                severity=perc_sev,
                direction_hint=perc_dir,
                horizon_days=ev.horizon_days,
                is_early_signal=is_early,
                perceived_fed_bps=ev.fed_bps,
                perceived_copper_delta=jitter(ev.copper_delta),
                perceived_power_delta=jitter(ev.power_price_delta),
                perceived_gpu_delay_days=jitter(ev.gpu_delay_delta),
                perceived_demand_delta=jitter(ev.train_demand_delta + ev.infer_demand_delta),
                perceived_efficiency_delta=jitter(ev.efficiency_delta),
                perceived_api_delta=jitter(ev.api_price_delta),
                source_tier=tier,
                credibility=cred,
                hop_count=hop,
                headline_anon=hl_anon,
                detail_anon=(prefix + det_anon) if prefix else det_anon,
            )
            self._schedule.setdefault(recv_day, []).append((agent_id, pe))
            self.lead_lag_records.append((role.value, ev.category.value, recv_day - ev.public_day, ev.is_rumor))

            # v4 Multi-Hop Rumor Debunking: schedule a high-credibility WIRE_CORRECTION 3-5 days later!
            if self.enable_multihop and ev.is_rumor and not self.symmetric:
                corr_day = recv_day + int(self.rng.integers(3, 6))
                if corr_day < self.calendar.num_days:
                    corr_pe = PerceivedEvent(
                        event_id=ev.event_id + "_DEBUNK",
                        day_received=corr_day,
                        date_str=self.calendar.date_str(corr_day),
                        category=EventCategory.NOISE_RUMOR,
                        headline=f"Correction: prior rumor denied ({ev.headline[:60]})",
                        detail="Official wire & vendor check debunk earlier social rumor; zero confirmed physical impact.",
                        severity=max(0.25, ev.severity * 0.60),
                        direction_hint=-base_dir * 0.45,
                        horizon_days=5,
                        is_early_signal=False,
                        source_tier="WIRE_CORRECTION",
                        credibility=0.92,
                        hop_count=1,
                        headline_anon=f"Official correction debunks earlier rumor: {hl_anon[:70]}",
                        detail_anon="Wire confirmation finds zero physical evidence backing the prior viral claim.",
                    )
                    self._schedule.setdefault(corr_day, []).append((agent_id, corr_pe))
        return ch

    def publish_cheap_talk(
        self,
        day_idx: int,
        speaker_id: str,
        speaker_role: AgentRole,
        stance: str,
        intensity: float,
        credibility: float,
        spot_now: float,
    ) -> Optional[Dict[str, Any]]:
        """Inject a strategic participant public statement into the live InfoBus for day_idx + 1 (strictly causal)."""
        if not self.enable_multihop or stance not in _CHEAP_TALK_TEMPLATES:
            return None
        deliver_day = day_idx + 1
        if deliver_day >= self.calendar.num_days:
            return None
        base_dir, hl, det = _CHEAP_TALK_TEMPLATES[stance]
        self._cheap_talk_seq += 1
        speakers = self._speaker_numbers.setdefault(speaker_role, {})
        number = speakers.setdefault(speaker_id, len(speakers) + 1)
        anon_speaker = f"{speaker_role.value}_PARTICIPANT_{number}"
        stmt_record = {
            "session": deliver_day,
            "speaker": anon_speaker,
            "role": speaker_role.value,
            "stance": stance,
            "intensity": round(intensity, 2),
            "credibility": round(credibility, 2),
            "direction": round(base_dir * intensity, 2),
        }
        # A morning decision must not leak tomorrow's statement into today's
        # shared closing brief. Publish to the tape on the announced session.
        self._pending_public_statements.setdefault(deliver_day, []).append(stmt_record.copy())

        for aid, ch in self.channels.items():
            if aid == speaker_id:
                continue
            # Retail & KOLs are much more gullible to cheap talk than seasoned institutional desks
            if ch.role in (AgentRole.RETAIL, AgentRole.KOL):
                eff_cred = min(0.85, credibility * 0.65 + 0.35)
                delay = int(self.rng.integers(0, 2))
            else:
                eff_cred = credibility * 0.70  # institutions heavily discount self-interested cheap talk!
                delay = 0
            d_day = deliver_day + delay
            if d_day >= self.calendar.num_days:
                continue
            pe = PerceivedEvent(
                event_id=f"CT_{self._cheap_talk_seq}_{deliver_day}",
                day_received=d_day,
                date_str=self.calendar.date_str(d_day),
                category=EventCategory.PARTICIPANT_STATEMENT,
                headline=f"[{anon_speaker}] {hl}",
                detail=det,
                severity=min(0.80, 0.35 + 0.40 * intensity),
                direction_hint=float(max(-1.0, min(1.0, base_dir * intensity))),
                horizon_days=20,
                is_early_signal=False,
                source_tier="PARTICIPANT_STATEMENT",
                credibility=eff_cred,
                hop_count=2,
                stated_by=anon_speaker,
                headline_anon=f"[{anon_speaker}] {hl}",
                detail_anon=f"[Strategic Public Statement, speaker_cred={credibility:.2f}] {det}",
            )
            self._schedule.setdefault(d_day, []).append((aid, pe))

        self._pending_stmt_evals.append(
            _PendingStatementEval(
                eval_day=deliver_day + 15,
                speaker_id=speaker_id,
                stated_dir=base_dir,
                spot_at_statement=spot_now,
            )
        )
        return stmt_record

    def evaluate_cheap_talk_reputation(self, day_idx: int, spot_now: float, agent_map: Dict[str, Any]) -> None:
        """15 days post-statement: reward truthful statements slightly, penalize misleading cheap talk sharply."""
        still_pending: List[_PendingStatementEval] = []
        for ev in self._pending_stmt_evals:
            if day_idx < ev.eval_day:
                still_pending.append(ev)
                continue
            agent = agent_map.get(ev.speaker_id)
            if agent is None:
                continue
            realized_ret = (spot_now / max(0.5, ev.spot_at_statement)) - 1.0
            aligned = (realized_ret * ev.stated_dir) > 0.02
            contradicted = (realized_ret * ev.stated_dir) < -0.04
            if contradicted:
                agent.public_credibility = max(0.12, agent.public_credibility - 0.16)
            elif aligned:
                agent.public_credibility = min(0.95, agent.public_credibility + 0.05)
        self._pending_stmt_evals = still_pending

    def update_kol_sentiment(self, sentiment_call: float, virality: float, target_slot: str = "M1") -> None:
        w = max(0.15, min(0.55, 0.25 + 0.30 * virality))
        self.kol_sentiment = float(max(-1.0, min(1.0, (1.0 - w) * self.kol_sentiment + w * sentiment_call)))
        if virality >= 0.45:
            self.kol_target_slot = target_slot
        # Blend KOL virality into public retail sentiment
        self.retail_sentiment = float(max(-1.0, min(1.0, 0.78 * self.retail_sentiment + 0.22 * sentiment_call * (0.5 + 0.5 * virality))))

    def deliver_day(self, day_idx: int, m1_ret_1d: float = 0.0) -> Dict[str, List[PerceivedEvent]]:
        """Update public Fed rate & retail sentiment, and return today's inbox per agent."""
        self.recent_public_statements.extend(self._pending_public_statements.pop(day_idx, ()))
        del self.recent_public_statements[:-20]
        if day_idx in self._fed_updates:
            self.public_fed_rate = max(0.0, self.public_fed_rate + self._fed_updates[day_idx])

        inbox: Dict[str, List[PerceivedEvent]] = {}
        retail_impulses: List[float] = []
        for aid, pe in self._schedule.get(day_idx, []):
            inbox.setdefault(aid, []).append(pe)
            ch = self.channels.get(aid)
            if ch is not None and ch.role is AgentRole.RETAIL:
                retail_impulses.append(pe.direction_hint * pe.severity)

        news_kick = float(np.mean(retail_impulses)) if retail_impulses else 0.0
        self.kol_sentiment *= 0.94
        self.retail_sentiment = float(
            max(-1.0, min(1.0, 0.88 * self.retail_sentiment + 0.16 * news_kick + 3.2 * m1_ret_1d + 0.05 * self.kol_sentiment))
        )
        return inbox

    def avg_delay_by_role(self) -> Dict[str, float]:
        buckets: Dict[str, List[int]] = {}
        for role, _, delay, is_rumor in self.lead_lag_records:
            if not is_rumor:
                buckets.setdefault(role, []).append(delay)
        return {r: float(np.mean(v)) for r, v in buckets.items()}
