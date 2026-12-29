"""Predatory Trader / Squeeze Hunter: exploits lagged COT crowding, roll bottlenecks & liquidation cascades."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..exchange import Exchange
from ..types import (
    AgentRole,
    MULTIPLIER,
    MarketSnapshot,
    SCALE,
    SPREAD_PAIRS,
    StrategyDirective,
    TENOR_SLOTS,
    distribute_bucket_weights,
    usd_to_micro,
)
from .base import BaseAgent


class PredatorFundAgent(BaseAgent):
    """Opportunistic squeeze hunter guided by LLM directives, lagged COT concentration, and orderbook depth."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        persona: str,
        init_futures_cash: float,
        rng: np.random.Generator,
        max_leverage: float = 2.6,
        max_oi_share: float = 0.18,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.PREDATOR,
            persona=persona,
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=True,
        )
        self.max_leverage = max_leverage
        self.max_oi_share = max_oi_share
        self.directive = StrategyDirective(
            target_ratio=0.0,
            tenor_weights={"M1": 0.45, "M2": 0.35, "Q1": 0.15, "Q2": 0.05, "Q3": 0.0},
            predator_mode="STAND_ASIDE",
            stop_loss_pct=0.14,
        )
        self._squeeze_start_day: int = -99
        self._cooldown_until_day: int = -1

    def evaluate_covenant_or_redemption(self, day_idx: int, exchange: Exchange) -> Optional[str]:
        if not self.v4_mode or not self.active:
            return None
        acc = exchange.accounts[self.agent_id]
        if acc.is_bankrupt or day_idx < self._redemption_cooldown_until:
            return None
        eq = exchange.equity(self.agent_id) / SCALE
        dd = (eq - self.peak_equity_usd) / max(1.0, self.peak_equity_usd)
        if dd < -0.32 and eq > 400_000.0:
            self._lp_redemption_count += 1
            self._redemption_cooldown_until = day_idx + 45
            exchange.withdraw(self.agent_id, usd_to_micro(eq * 0.25))
            self.peak_equity_usd = max(400_000.0, exchange.equity(self.agent_id) / SCALE)
            self.directive.predator_mode = "STAND_ASIDE"
            self.directive.target_ratio = 0.0
            return "LP_REDEMPTION"
        return None

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        acc = exchange.accounts[self.agent_id]
        if not self.active or acc.is_bankrupt:
            return
        active_slots = list(snap.active_slots or TENOR_SLOTS)
        m1_slot = active_slots[0]
        m1_sym = snap.slot_to_symbol.get(m1_slot)
        if not m1_sym or m1_sym not in snap.contracts:
            return
        m1_cs = snap.contracts[m1_sym]
        m1_p = m1_cs.mark_price / SCALE
        eq = max(0.0, exchange.equity(self.agent_id) / SCALE)
        self.peak_equity_usd = max(self.peak_equity_usd, eq)

        # Hard drawdown stop-loss & anti-butterfly max-hold exit (prevents infinite limit-lock!)
        if self._last_wakeup_day >= 0 and self._last_wakeup_eq > 0:
            ret_since = (eq - self._last_wakeup_eq) / max(1.0, self._last_wakeup_eq)
            if ret_since < -min(0.18, self.directive.stop_loss_pct) and acc.total_abs_qty() > 0:
                if self.v4_mode:
                    exchange.cancel_all_for_agent(self.agent_id)
                self._stop_loss_triggered_today = True
                self._since_wakeup_stops += 1
                self._cooldown_until_day = snap.day_idx + 10
                for sym in list(acc.positions.keys()):
                    q = acc.qty(sym)
                    if q != 0:
                        self._execute_delta(exchange, snap, sym, -q, urgency="URGENT", max_slice_qty=55)
                return

        mode = self.directive.predator_mode
        if snap.day_idx < self._cooldown_until_day or mode == "STAND_ASIDE":
            if self.v4_mode:
                exchange.cancel_all_for_agent(self.agent_id)
            # Smoothly flatten any leftover positions when standing aside
            for sym in list(acc.positions.keys()):
                q = acc.qty(sym)
                if abs(q) >= 4:
                    self._execute_delta(exchange, snap, sym, -q // 2 or (-q), urgency="NORMAL", max_slice_qty=35)
            return

        # Anti-butterfly time cap: an active squeeze leg auto-unwinds if held > 15 days without new directive
        if self._last_wakeup_day >= 0 and (snap.day_idx - self._last_wakeup_day) > 15 and mode in ("SQUEEZE_LONG", "SQUEEZE_SHORT"):
            if self.v4_mode:
                exchange.cancel_all_for_agent(self.agent_id)
            for sym in list(acc.positions.keys()):
                q = acc.qty(sym)
                if abs(q) >= 4:
                    self._execute_delta(exchange, snap, sym, -q // 3 or (-q), urgency="NORMAL", max_slice_qty=30)
            return

        # Respect strict OI concentration cap (<= 18% of market OI) to avoid cornering/blowing up market
        total_oi = sum(c.open_interest for c in snap.contracts.values())
        oi_cap = max(40, int(total_oi * self.max_oi_share))
        risk_scale = 0.45 if self.directive.risk_mode == "DEFENSIVE" else (1.15 if self.directive.risk_mode == "OPPORTUNISTIC" else 0.85)
        max_notional = eq * self.max_leverage * risk_scale
        base_contracts = min(float(oi_cap), max_notional / max(1000.0, m1_p * MULTIPLIER))
        base_contracts *= self.participation_factor(snap.day_idx)

        urg = self.directive.execution_urgency
        # Prefer striking in thinner slices (slice 0 or 4/5) during roll/squeeze attacks
        if urg != "URGENT" and snap.slice_idx % 2 == 1:
            return
        if self.v4_mode:
            exchange.cancel_all_for_agent(self.agent_id)

        # v4.1 Unified target position vector (combines directional + spread targets without left/right hand conflict!)
        dir_sig = self.directive.target_ratio
        if abs(dir_sig) < 0.05:
            if mode == "SQUEEZE_LONG":
                dir_sig = 0.55
            elif mode == "SQUEEZE_SHORT":
                dir_sig = -0.55

        slot_dtes = {
            s: snap.contracts[snap.slot_to_symbol[s]].dte
            for s in active_slots
            if s in snap.slot_to_symbol and snap.slot_to_symbol[s] in snap.contracts
        }
        suite_w = {"G1_": 0.65, "G2_": 0.35} if any(s.startswith("G1_") for s in active_slots) else None
        slot_weights = distribute_bucket_weights(self.directive.tenor_weights, active_slots, slot_dtes, suite_weights=suite_w)
        target_by_slot: Dict[str, int] = {
            slot: int(round(dir_sig * base_contracts * slot_weights.get(slot, 0.0)))
            for slot in active_slots
        }

        # Add explicit spread targets (maps M1-M2 onto G1_M1-G1_M2 if split-model)
        sp_targets = dict(self.directive.spread_targets)
        front_pair = f"{active_slots[0]}-{active_slots[1]}" if len(active_slots) >= 2 else "M1-M2"
        if not sp_targets and self.enable_native_spreads:
            if mode == "SQUEEZE_LONG":
                sp_targets[front_pair] = 0.45
            elif mode == "SQUEEZE_SHORT":
                sp_targets[front_pair] = -0.45
        for pair_id, nslot, fslot in getattr(exchange, "active_spread_pairs", SPREAD_PAIRS):
            sp_sig = float(sp_targets.get(pair_id, sp_targets.get(pair_id.replace("G1_", ""), 0.0)))
            if abs(sp_sig) >= 0.08 and nslot in target_by_slot and fslot in target_by_slot:
                leg_q = int(round(sp_sig * base_contracts * 0.42))
                target_by_slot[nslot] += leg_q
                target_by_slot[fslot] -= leg_q

        # Never carry a squeeze into expiry settlement day & respect OI cap per leg
        leg_cap = max(30, int(round(base_contracts * 0.85)))
        for slot in active_slots:
            target_by_slot[slot] = max(-leg_cap, min(leg_cap, target_by_slot[slot]))
            sym = snap.slot_to_symbol.get(slot)
            if sym in snap.contracts and snap.contracts[sym].dte <= 2:
                target_by_slot[slot] = 0

        frac = 0.40 if urg == "URGENT" else 0.25
        self._execute_unified_slot_targets(
            exchange, snap, target_by_slot,
            urgency=urg, execution_style=self.directive.execution_style,
            max_slice_qty=45, spread_slice_cap=35, frac=frac, min_band=5,
        )
