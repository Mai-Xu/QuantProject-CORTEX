"""v4 Behavioral Retail Ecology: 6 Archetypes + Psychological State Machine + Social Contagion + LLM KOLs."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np

from ..exchange import Exchange
from ..types import (
    AgentRole,
    EventCategory,
    MULTIPLIER,
    MarketSnapshot,
    SCALE,
    StrategyDirective,
    usd_to_micro,
)
from .base import BaseAgent


RETAIL_ARCHETYPES: tuple[tuple[str, int], ...] = (
    ("AI_FAITH_HODLER", 12),   # structural bull, dip-buyer, stubborn holder across M1/M2/Q1
    ("FOMO_CHASER", 12),       # high-leverage breakout chaser on M1, -10% panic stop
    ("BUBBLE_SKEPTIC", 10),    # shorts Q1/Q2 on efficiency/API-war/rumor news
    ("DEV_EXTRAPOLATOR", 10),  # over-extrapolates API price cuts & open-weight launches to compute collapse
    ("COPY_TRADER", 10),       # social neighbor contagion + KOL follower
    ("DCA_PASSIVE", 6),        # low-leverage periodic allocator
)


class RetailKOLAgent(BaseAgent):
    """LLM-powered retail opinion leader (KOL) who translates multi-hop news/rumors into viral social sentiment."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        persona: str,
        bias_style: str,       # AI_BULL | BUBBLE_BEAR | DEV_INSIDER
        rng: np.random.Generator,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.KOL,
            persona=persona,
            init_futures_cash=0.0,
            rng=rng,
            is_strategic=True,
        )
        self.bias_style = bias_style
        self.directive = StrategyDirective(
            target_ratio=0.0,
            tenor_weights={"M1": 0.6, "M2": 0.25, "Q1": 0.15, "Q2": 0.0, "Q3": 0.0},
            kol_signal={"sentiment_call": 0.0, "target_slot": "M1", "virality": 0.4, "narrative_tag": "neutral"},
        )
        self.last_broadcast_day: int = -99

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        # KOLs broadcast narratives & sentiment; they do not place exchange orders directly
        return


class BehavioralRetailAgent(BaseAgent):
    """Behavioral finance retail trader with archetype biases, 4-state psychological FSM, and social contagion."""

    def __init__(
        self,
        agent_id: str,
        init_futures_cash: float,
        rng: np.random.Generator,
        archetype: str,
        cohort_stage: int = 0,     # 0=pioneer, 1=viral wave 1, 2=viral wave 2, 3=viral wave 3
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=agent_id,
            role=AgentRole.RETAIL,
            persona=f"Behavioral retail trader ({archetype})",
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=False,
        )
        self.archetype = archetype
        self.cohort_stage = cohort_stage
        self.psych_state: str = "CALM"   # CALM | EUPHORIC | REVENGE | CAPITULATED_DORMANT
        self.psych_timer: int = 0
        self.reentry_count: int = 0
        self.neighbor_ids: List[str] = []
        self.last_stance: float = 0.0    # observable to social neighbors [-1, 1]
        self._entry_ref: float = 0.0
        self._last_day: int = -1
        self._recent_loss_streak: int = 0
        self.m1_hist: Deque[float] = deque(maxlen=25)
        self._dev_shock_signal: float = 0.0

        # Archetype-specific structural behavioral parameters
        if archetype == "AI_FAITH_HODLER":
            self.pref_leverage = float(rng.uniform(2.0, 3.4))
            self.stop_loss_pct = float(rng.uniform(0.22, 0.35))
            self.trade_prob = float(rng.uniform(0.12, 0.24))
            self.fav_slot = str(rng.choice(["M1", "M2", "Q1"], p=[0.35, 0.40, 0.25]))
            self.herd_weight = float(rng.uniform(0.15, 0.35))
        elif archetype == "FOMO_CHASER":
            self.pref_leverage = float(rng.uniform(3.6, 5.5))
            self.stop_loss_pct = float(rng.uniform(0.08, 0.12))
            self.trade_prob = float(rng.uniform(0.24, 0.40))
            self.fav_slot = str(rng.choice(["M1", "M2"], p=[0.82, 0.18]))
            self.herd_weight = float(rng.uniform(0.45, 0.75))
        elif archetype == "BUBBLE_SKEPTIC":
            self.pref_leverage = float(rng.uniform(2.6, 4.2))
            self.stop_loss_pct = float(rng.uniform(0.12, 0.18))
            self.trade_prob = float(rng.uniform(0.16, 0.30))
            self.fav_slot = str(rng.choice(["M2", "Q1", "Q2"], p=[0.20, 0.45, 0.35]))
            self.herd_weight = float(rng.uniform(0.20, 0.40))
        elif archetype == "DEV_EXTRAPOLATOR":
            self.pref_leverage = float(rng.uniform(2.5, 4.0))
            self.stop_loss_pct = float(rng.uniform(0.12, 0.20))
            self.trade_prob = float(rng.uniform(0.18, 0.32))
            self.fav_slot = str(rng.choice(["M1", "M2", "Q1"], p=[0.40, 0.35, 0.25]))
            self.herd_weight = float(rng.uniform(0.25, 0.45))
        elif archetype == "COPY_TRADER":
            self.pref_leverage = float(rng.uniform(3.0, 4.8))
            self.stop_loss_pct = float(rng.uniform(0.10, 0.16))
            self.trade_prob = float(rng.uniform(0.20, 0.35))
            self.fav_slot = str(rng.choice(["M1", "M2", "Q1"], p=[0.65, 0.25, 0.10]))
            self.herd_weight = float(rng.uniform(0.55, 0.85))
        else:  # DCA_PASSIVE
            self.pref_leverage = float(rng.uniform(1.1, 1.8))
            self.stop_loss_pct = 0.30
            self.trade_prob = float(rng.uniform(0.08, 0.16))
            self.fav_slot = str(rng.choice(["M2", "Q1", "Q2"], p=[0.40, 0.40, 0.20]))
            self.herd_weight = 0.10

    def receive_events(self, events) -> None:
        super().receive_events(events)
        self._dev_shock_signal *= 0.88
        for ev in events:
            if ev.category in (EventCategory.API_PRICING, EventCategory.ALGO_EFFICIENCY):
                # Semi-technical developers chronically extrapolate token price cuts into permanent GPU collapse
                self._dev_shock_signal = float(max(-1.5, min(1.5, self._dev_shock_signal - 0.85 * ev.severity)))
            elif ev.category is EventCategory.AI_RELEASE and ("open" in ev.headline.lower() or "open" in ev.headline_anon.lower()):
                self._dev_shock_signal = float(max(-1.5, min(1.5, self._dev_shock_signal - 0.45 * ev.severity)))

    def update_psychology(self, exchange: Exchange, day_idx: int, snap: MarketSnapshot) -> None:
        """Daily psychological FSM update (house-money, revenge trading, capitulation/dormancy, viral re-entry)."""
        if not self.active:
            return
        acc = exchange.accounts[self.agent_id]
        eq = exchange.equity(self.agent_id) / SCALE
        self.peak_equity_usd = max(self.peak_equity_usd, eq)
        init_ref = max(10_000.0, self.effective_init_capital + getattr(self, "cum_topups_usd", 0.0))
        cum_ret = (eq - init_ref) / init_ref
        dd = (eq - self.peak_equity_usd) / max(1.0, self.peak_equity_usd)

        if self.psych_timer > 0:
            self.psych_timer -= 1

        # Capitulation after bankruptcy/liquidation or deep -42% drawdown
        if acc.is_bankrupt or dd < -0.42 or eq < init_ref * 0.25:
            if self.psych_state != "CAPITULATED_DORMANT":
                self.psych_state = "CAPITULATED_DORMANT"
                self.psych_timer = int(self.rng.integers(22, 48))
                self.last_stance = 0.0
            elif self.psych_timer <= 0 and self.reentry_count < 2 and (abs(snap.kol_sentiment) > 0.45 or snap.realized_vol_20d > 0.42):
                # Retail capitulator gets lured back by viral headlines with a small fresh top-up (exact deposit!)
                if eq < init_ref * 0.40:
                    topup = float(self.rng.uniform(15_000.0, 35_000.0))
                    acc.is_bankrupt = False
                    exchange.deposit(self.agent_id, usd_to_micro(topup))
                    if self.v43_realism:
                        self.cum_topups_usd = getattr(self, "cum_topups_usd", 0.0) + topup
                    else:
                        self.effective_init_capital += topup
                    self.peak_equity_usd = exchange.equity(self.agent_id) / SCALE
                self.reentry_count += 1
                self.psych_state = "CALM"
            return

        # House-money euphoria after big profits
        if cum_ret > 0.25 and dd > -0.08:
            self.psych_state = "EUPHORIC"
            self.psych_timer = 15
        # Revenge trading after sharp recent loss (-15% to -35%)
        elif -0.35 <= dd <= -0.15 and self.psych_state in ("CALM", "EUPHORIC") and self.archetype in ("FOMO_CHASER", "COPY_TRADER", "BUBBLE_SKEPTIC"):
            self.psych_state = "REVENGE"
            self.psych_timer = int(self.rng.integers(6, 13))
        elif self.psych_timer <= 0 and self.psych_state in ("EUPHORIC", "REVENGE"):
            self.psych_state = "CALM"

    def act_with_network(self, exchange: Exchange, snap: MarketSnapshot, peer_stances: Dict[str, float]) -> None:
        acc = exchange.accounts[self.agent_id]
        if not self.active or acc.is_bankrupt:
            return
        active_slots = list(snap.active_slots or ("M1", "M2", "Q1", "Q2", "Q3"))
        m1_slot = active_slots[0]
        m1_sym = snap.slot_to_symbol.get(m1_slot)
        if not m1_sym or m1_sym not in snap.contracts:
            return
        m1_p = snap.contracts[m1_sym].mark_price / SCALE
        if snap.day_idx != self._last_day:
            self.m1_hist.append(m1_p)
            self._last_day = snap.day_idx
            self.update_psychology(exchange, snap.day_idx, snap)

        # If capitulated & dormant, cancel stale orders, flatten leftover exposure and sit out
        if self.psych_state == "CAPITULATED_DORMANT":
            if self.v4_mode:
                exchange.cancel_all_for_agent(self.agent_id)
            for sym in list(acc.positions.keys()):
                q = acc.qty(sym)
                if q != 0:
                    self._execute_delta(exchange, snap, sym, -q, urgency="NORMAL", max_slice_qty=15)
            return

        # Force-roll/exit front month right on expiry day
        if snap.contracts[m1_sym].dte <= 1 and acc.qty(m1_sym) != 0 and float(self.rng.random()) < 0.78:
            if self.v4_mode:
                exchange.cancel_all_for_agent(self.agent_id)
            self._execute_delta(exchange, snap, m1_sym, -acc.qty(m1_sym), urgency="URGENT", max_slice_qty=20)
            return

        # Choose slot cleanly across classic_5, sparse_24m, dense_monthly, or split_single_model!
        pref = ""
        if any(s.startswith("G1_") for s in active_slots):
            pref = "G2_" if (float(self.rng.random()) < max(0.15, snap.gen2_market_share)) else "G1_"
        desired = self.fav_slot
        if self.archetype in ("COPY_TRADER", "FOMO_CHASER") and abs(snap.kol_sentiment) > 0.45 and float(self.rng.random()) < 0.55:
            kts = snap.kol_target_slot
            if kts in snap.slot_to_symbol:
                desired = kts
                pref = ""
            elif kts in ("M1", "M2", "Q1"):
                desired = kts
            else:
                desired = "M1"
        slot = f"{pref}{desired}"
        if slot not in snap.slot_to_symbol:
            # Map Q1/Q2 onto matching dense monthly slots (e.g., M4/M7) when dense_monthly is active
            fallback_map = {"Q1": f"{pref}M4", "Q2": f"{pref}M7", "M2": f"{pref}M2", "M1": f"{pref}M1"}
            slot = fallback_map.get(desired, m1_slot)
        sym = snap.slot_to_symbol.get(slot)
        if not sym or sym not in snap.contracts:
            return
        cs = snap.contracts[sym]
        cur_q = acc.qty(sym)
        p_now = cs.mark_price / SCALE

        # Psychological adjustments to leverage & stop-loss
        lev_mult = 1.25 if self.psych_state == "EUPHORIC" else (1.20 if self.psych_state == "REVENGE" else 1.0)
        eff_stop = self.stop_loss_pct * (1.25 if self.psych_state == "EUPHORIC" else (0.75 if self.psych_state == "REVENGE" else 1.0))

        if cur_q != 0 and self._entry_ref > 0:
            ret_since = (p_now / self._entry_ref - 1.0) * (1 if cur_q > 0 else -1)
            if ret_since < -eff_stop:
                if self.v4_mode:
                    exchange.cancel_all_for_agent(self.agent_id)
                self._execute_delta(exchange, snap, sym, -cur_q, urgency="URGENT", max_slice_qty=25)
                self._entry_ref = 0.0
                self._recent_loss_streak += 1
                self.last_stance = 0.0
                return

        # Boredom drop-off: during quiet drift, retail trades much less frequently!
        boredom_mult = 0.35 if (snap.realized_vol_20d < 0.17 and abs(snap.kol_sentiment) < 0.25 and abs(snap.retail_sentiment) < 0.25) else 1.0
        if float(self.rng.random()) > self.trade_prob * boredom_mult:
            return
        if self.v4_mode:
            exchange.cancel_all_for_agent(self.agent_id)

        ret5 = (m1_p / self.m1_hist[-6] - 1.0) if len(self.m1_hist) >= 6 else 0.0
        ret15 = (m1_p / self.m1_hist[-16] - 1.0) if len(self.m1_hist) >= 16 else ret5
        peer_avg = float(np.mean([peer_stances.get(nid, 0.0) for nid in self.neighbor_ids])) if self.neighbor_ids else 0.0
        social_sig = 0.45 * snap.retail_sentiment + 0.35 * snap.kol_sentiment + 0.20 * peer_avg
        noise = float(self.rng.normal(0.0, 0.22))

        if self.archetype == "AI_FAITH_HODLER":
            # Structural bull: buys dips, rallies with AI hype, rarely shorts
            dip_buy = max(0.0, -4.5 * ret15)
            sig = 0.42 + dip_buy + 0.45 * max(0.0, self.signal_short + self.signal_far) + 0.25 * social_sig + 0.5 * noise
            sig = max(-0.15, sig)
        elif self.archetype == "FOMO_CHASER":
            sig = 8.5 * ret5 + self.herd_weight * social_sig + 0.40 * self.signal_short + noise
        elif self.archetype == "BUBBLE_SKEPTIC":
            # Bears on far curve whenever efficiency/API/rumor hits or rallies look stretched
            sig = -0.25 - 3.5 * max(0.0, ret15) + 0.90 * min(0.0, self.signal_far + self.signal_short) + 0.35 * self._dev_shock_signal + 0.25 * social_sig + noise
        elif self.archetype == "DEV_EXTRAPOLATOR":
            # Overreacts to API cuts / open-weight models as structural GPU demand death
            sig = 0.95 * self._dev_shock_signal + 0.55 * self.signal_short + 0.35 * social_sig + noise
        elif self.archetype == "COPY_TRADER":
            sig = 0.85 * social_sig + 4.0 * ret5 + 0.6 * noise
        else:  # DCA_PASSIVE
            sig = 0.38 - 1.5 * ret15 + 0.15 * noise

        sig = float(max(-1.0, min(1.0, sig)))
        self.last_stance = sig
        eq = max(0.0, exchange.equity(self.agent_id) / SCALE)
        max_q = int((eq * self.pref_leverage * lev_mult) / max(1000.0, p_now * MULTIPLIER) * self.participation_factor(snap.day_idx))
        max_q = min(max_q, 65)  # hard per-retail position cap prevents single-retail butterfly anomaly
        target_q = int(round(sig * max_q)) if abs(sig) > 0.24 else 0
        delta = target_q - cur_q
        if abs(delta) >= 1:
            urg = "URGENT" if self.psych_state == "REVENGE" else "NORMAL"
            self._execute_delta(exchange, snap, sym, delta, urgency=urg, max_slice_qty=14)
            if cur_q == 0 and acc.qty(sym) != 0:
                self._entry_ref = p_now

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        self.act_with_network(exchange, snap, {})
