"""Speculators: Macro Fund (LLM-authoritative directional + native spreads), CTA (LLM-authoritative trend/vol), and legacy Retail."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional

import numpy as np

from ..exchange import Exchange
from ..types import (
    AgentRole,
    MULTIPLIER,
    MarketSnapshot,
    SCALE,
    SPREAD_PAIRS,
    SPREAD_PAIR_IDS,
    StrategyDirective,
    TENOR_SLOTS,
    distribute_bucket_weights,
    resolve_spread_targets_to_slots,
    usd_to_micro,
)
from .base import BaseAgent


class MacroFundAgent(BaseAgent):
    """Institutional macro fund: in v4, LLM directly commands directional & curve-spread exposure."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        persona: str,
        init_futures_cash: float,
        rng: np.random.Generator,
        style: str = "FUNDAMENTAL",  # FUNDAMENTAL | VALUE
        max_leverage: float = 2.4,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.MACRO_FUND,
            persona=persona,
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=True,
        )
        self.style = style
        self.max_leverage = max_leverage
        self.directive = StrategyDirective(
            target_ratio=0.0,
            tenor_weights={"M1": 0.12, "M2": 0.24, "Q1": 0.28, "Q2": 0.22, "Q3": 0.14},
        )
        self._stop_ref_eq: float = init_futures_cash

    def evaluate_covenant_or_redemption(self, day_idx: int, exchange: Exchange) -> Optional[str]:
        """v4 LP Redemption: if drawdown breaches -35%, LPs redeem 25% of free margin & force de-risk."""
        if not self.v4_mode or not self.active:
            return None
        acc = exchange.accounts[self.agent_id]
        if acc.is_bankrupt or day_idx < self._redemption_cooldown_until:
            return None
        eq = exchange.equity(self.agent_id) / SCALE
        dd = (eq - self.peak_equity_usd) / max(1.0, self.peak_equity_usd)
        if dd < -0.35 and eq > 500_000.0:
            self._lp_redemption_count += 1
            self._redemption_cooldown_until = day_idx + 45
            redeem = eq * 0.22
            exchange.withdraw(self.agent_id, usd_to_micro(redeem))
            self.peak_equity_usd = max(500_000.0, exchange.equity(self.agent_id) / SCALE)
            self.directive.risk_mode = "DEFENSIVE"
            self.directive.target_ratio *= 0.45
            return "LP_REDEMPTION"
        return None

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        acc = exchange.accounts[self.agent_id]
        if not self.active or acc.is_bankrupt:
            return
        urg = self.directive.execution_urgency
        fresh_major = self.enable_microstructure_v4 and any(ev.severity >= 0.70 for ev in self.inbox_today) and snap.slice_idx < 2
        if urg != "URGENT" and not fresh_major and snap.slice_idx % 2 == 1:
            return
        if self.v4_mode:
            exchange.cancel_all_for_agent(self.agent_id)

        eq = max(0.0, exchange.equity(self.agent_id) / SCALE)
        self.peak_equity_usd = max(self.peak_equity_usd, eq)
        active_slots = list(snap.active_slots or TENOR_SLOTS)
        m1_slot = active_slots[0]
        m1_sym = snap.slot_to_symbol.get(m1_slot)
        if not m1_sym or m1_sym not in snap.contracts:
            return
        m1_p = snap.contracts[m1_sym].mark_price / SCALE

        # v4 dynamic stop-loss check enforced by fast layer
        if self.v4_mode and self._last_wakeup_day >= 0 and self._last_wakeup_eq > 0:
            ret_since = (eq - self._last_wakeup_eq) / max(1.0, self._last_wakeup_eq)
            if ret_since < -self.directive.stop_loss_pct and acc.total_abs_qty() > 0:
                self._stop_loss_triggered_today = True
                self._since_wakeup_stops += 1
                for sym in list(acc.positions.keys()):
                    q = acc.qty(sym)
                    if q != 0:
                        self._execute_delta(exchange, snap, sym, -q // 2 or (-1 if q > 0 else 1), urgency="URGENT", max_slice_qty=45)
                return

        sh = snap.spot_history
        s_now = snap.spot_index
        r40 = ((s_now / sh[-41]) - 1.0) if len(sh) >= 41 else 0.0
        risk_scale = 0.50 if self.directive.risk_mode == "DEFENSIVE" else (1.15 if self.directive.risk_mode == "OPPORTUNISTIC" else 0.85)
        max_notional = eq * self.max_leverage * risk_scale
        base_contracts = max_notional / max(1000.0, m1_p * MULTIPLIER)
        base_contracts *= self.participation_factor(snap.day_idx)

        if self.v4_mode:
            # v4.3 multi-slot unified net-leg target vector with butterfly-overshoot profit-take guard!
            slot_dtes = {
                s: snap.contracts[snap.slot_to_symbol[s]].dte
                for s in active_slots
                if s in snap.slot_to_symbol and snap.slot_to_symbol[s] in snap.contracts
            }
            suite_w = None
            if any(s.startswith("G1_") for s in active_slots):
                g2s = max(0.15, min(0.85, snap.gen2_market_share))
                suite_w = {"G1_": 1.0 - g2s, "G2_": g2s}
            slot_weights = distribute_bucket_weights(self.directive.tenor_weights, active_slots, slot_dtes, suite_weights=suite_w)
            target_by_slot: Dict[str, int] = {slot: 0 for slot in active_slots}
            for idx, slot in enumerate(active_slots):
                sym = snap.slot_to_symbol.get(slot)
                if not sym or sym not in snap.contracts:
                    continue
                cs = snap.contracts[sym]
                p_usd = cs.mark_price / SCALE
                ref_s = snap.gen1_spot_index if (slot.startswith("G1_") and snap.gen1_spot_index) else (
                    snap.gen2_spot_norm_index if (slot.startswith("G2_") and snap.gen2_spot_norm_index) else s_now
                )
                dte_yr = max(1.0, float(cs.dte)) / 252.0
                norm_pos = min(1.0, dte_yr)
                if self.style == "FUNDAMENTAL":
                    shock_adj = 0.06 * self.signal_short * (1.0 - 0.5 * norm_pos) + 0.08 * self.signal_far * (0.4 + 0.6 * norm_pos) - 0.03 * self.signal_rate * dte_yr
                    fair = ref_s * (1.0 + max(-0.15, min(0.15, shock_adj)))
                else:
                    fair = ref_s * (1.0 + max(-0.10, min(0.10, -0.10 * r40 * dte_yr)))
                soft_mis = float(np.tanh(((fair - p_usd) / max(0.5, fair)) / 0.12))
                slope_tilt = (self.directive.curve_slope_bet * (norm_pos - 0.45) * 0.70) if not self.directive.spread_targets else 0.0
                sig = float(max(-1.0, min(1.0, 0.85 * self.directive.target_ratio + 0.15 * soft_mis + slope_tilt)))
                target_by_slot[slot] = int(round(sig * base_contracts * slot_weights.get(slot, 0.0) * 0.85))

            spread_budget = base_contracts * 0.35
            sp_targets = dict(self.directive.spread_targets)
            if not sp_targets and abs(self.directive.curve_slope_bet) > 0.12 and self.enable_native_spreads:
                sb = -self.directive.curve_slope_bet
                sp_targets = {"M1-M2": sb * 0.45, "M2-Q1": sb * 0.35, "Q1-Q2": sb * 0.20}
            for nslot, fslot, sig_sp in resolve_spread_targets_to_slots(sp_targets, active_slots, suite_weights=suite_w):
                if abs(sig_sp) >= 0.03 and nslot in target_by_slot and fslot in target_by_slot:
                    # v4.3 P1 FIX: Butterfly/spread overshoot take-profit guard prevents 21-day blind pile-in!
                    if self.v43_realism:
                        nsym = snap.slot_to_symbol.get(nslot)
                        fsym = snap.slot_to_symbol.get(fslot)
                        if nsym in snap.contracts and fsym in snap.contracts:
                            sp_usd = (snap.contracts[nsym].mark_price - snap.contracts[fsym].mark_price) / SCALE
                            if (sig_sp > 0 and sp_usd > 0.45) or (sig_sp < 0 and sp_usd < -0.45):
                                sig_sp *= 0.20  # take profit when spread already dislocated >45c in our favor!
                    leg_q = int(round(sig_sp * spread_budget))
                    target_by_slot[nslot] += leg_q
                    target_by_slot[fslot] -= leg_q

            max_slot_q = max(30, int(round(base_contracts * 0.65)))
            for slot in active_slots:
                target_by_slot[slot] = max(-max_slot_q, min(max_slot_q, target_by_slot[slot]))
                sym = snap.slot_to_symbol.get(slot)
                if sym in snap.contracts and snap.contracts[sym].dte <= 2:
                    target_by_slot[slot] = 0

            cap = 45 if (urg == "URGENT" or fresh_major) else 20
            frac = 0.38 if fresh_major else (0.26 if urg == "URGENT" else 0.15)
            self._execute_unified_slot_targets(
                exchange, snap, target_by_slot,
                urgency=urg, execution_style=self.directive.execution_style,
                max_slice_qty=cap, spread_slice_cap=30, frac=frac, min_band=6,
            )
            return

        # Legacy v3 formula path (preserved when v4_mode=False)
        for idx, slot in enumerate(TENOR_SLOTS):
            sym = snap.slot_to_symbol.get(slot)
            if not sym or sym not in snap.contracts:
                continue
            cs = snap.contracts[sym]
            p_usd = cs.mark_price / SCALE
            dte_yr = max(1.0, float(cs.dte)) / 252.0
            if self.style == "FUNDAMENTAL":
                shock_adj = (0.075 * self.signal_short * (1.0 - 0.16 * idx)
                             + 0.105 * self.signal_far * (0.35 + 0.18 * idx)
                             - 0.04 * self.signal_rate * dte_yr
                             + 0.045 * self.directive.target_ratio
                             + 0.035 * self.directive.curve_slope_bet * (idx - 2) / 2.0)
                fair = s_now * (1.0 + max(-0.18, min(0.18, shock_adj + 0.20 * r40 * dte_yr)))
            else:
                fair = s_now * (1.0 + max(-0.12, min(0.12, 0.04 * self.directive.target_ratio - 0.12 * r40 * dte_yr)))
            mispricing = (fair - p_usd) / max(0.5, fair)
            if abs(mispricing) < 0.032:
                continue
            eff_gap = mispricing - (0.032 if mispricing > 0 else -0.032)
            sig = float(np.tanh(eff_gap / 0.075))
            target_q = int(round(sig * base_contracts * self.directive.tenor_weights.get(slot, 0.2) * 0.90))
            if slot == "M1" and cs.dte <= 2:
                target_q = 0
            delta = target_q - acc.qty(sym)
            if abs(delta) >= 6:
                cap = 32 if urg == "URGENT" else 14
                sd = int(round(delta * (0.20 if urg == "URGENT" else 0.08)))
                self._execute_delta(exchange, snap, sym, sd if sd != 0 else (6 if delta > 0 else -6), urgency=urg, max_slice_qty=cap)


class CTAAgent(BaseAgent):
    """Volatility-targeted CTA: in v4, LLM holds 90% directional authority while fast layer manages vol-cap & stop-loss."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        persona: str,
        init_futures_cash: float,
        rng: np.random.Generator,
        fast_win: int = 10,
        slow_win: int = 35,
        target_vol: float = 0.22,
        max_leverage: float = 2.6,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.CTA,
            persona=persona,
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=True,
        )
        self.fast_win = fast_win
        self.slow_win = slow_win
        self.target_vol = target_vol
        self.max_leverage = max_leverage
        self.m1_hist: Deque[float] = deque(maxlen=max(slow_win + 5, 100))
        self._last_day = -1
        self.last_fast_ma: float = 0.0
        self.last_slow_ma: float = 0.0
        self.last_trend_sig: float = 0.0

    def evaluate_covenant_or_redemption(self, day_idx: int, exchange: Exchange) -> Optional[str]:
        if not self.v4_mode or not self.active:
            return None
        acc = exchange.accounts[self.agent_id]
        if acc.is_bankrupt or day_idx < self._redemption_cooldown_until:
            return None
        eq = exchange.equity(self.agent_id) / SCALE
        dd = (eq - self.peak_equity_usd) / max(1.0, self.peak_equity_usd)
        if dd < -0.35 and eq > 400_000.0:
            self._lp_redemption_count += 1
            self._redemption_cooldown_until = day_idx + 45
            redeem = eq * 0.25
            exchange.withdraw(self.agent_id, usd_to_micro(redeem))
            self.peak_equity_usd = max(400_000.0, exchange.equity(self.agent_id) / SCALE)
            self.directive.risk_mode = "DEFENSIVE"
            self.directive.target_ratio *= 0.40
            return "LP_REDEMPTION"
        return None

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        acc = exchange.accounts[self.agent_id]
        if not self.active or acc.is_bankrupt:
            return
        urg = self.directive.execution_urgency
        active_slots = list(snap.active_slots or TENOR_SLOTS)
        m1_slot = active_slots[0]
        m1_sym = snap.slot_to_symbol.get(m1_slot)
        if not m1_sym or m1_sym not in snap.contracts:
            return
        m1_p = snap.contracts[m1_sym].mark_price / SCALE
        if snap.day_idx != self._last_day:
            self.m1_hist.append(m1_p)
            self._last_day = snap.day_idx

        if len(self.m1_hist) >= self.fast_win + 2:
            arr = np.fromiter(self.m1_hist, dtype=float)
            self.last_fast_ma = float(arr[-self.fast_win:].mean())
            self.last_slow_ma = float(arr[-min(len(arr), self.slow_win):].mean())
            trend = (self.last_fast_ma - self.last_slow_ma) / max(0.5, self.last_slow_ma)
            self.last_trend_sig = float(np.tanh(trend / 0.045))
        else:
            self.last_fast_ma = m1_p
            self.last_slow_ma = m1_p
            self.last_trend_sig = 0.0

        fresh_major = self.enable_microstructure_v4 and any(ev.severity >= 0.70 for ev in self.inbox_today) and snap.slice_idx < 2
        if (snap.slice_idx % 2 == 1 and urg != "URGENT" and not fresh_major) or len(self.m1_hist) < self.fast_win + 2:
            return
        if self.v4_mode:
            exchange.cancel_all_for_agent(self.agent_id)

        eq = max(0.0, exchange.equity(self.agent_id) / SCALE)
        self.peak_equity_usd = max(self.peak_equity_usd, eq)

        # v4 dynamic stop-loss check enforced by fast layer
        if self.v4_mode and self._last_wakeup_day >= 0 and self._last_wakeup_eq > 0:
            ret_since = (eq - self._last_wakeup_eq) / max(1.0, self._last_wakeup_eq)
            if ret_since < -self.directive.stop_loss_pct and acc.total_abs_qty() > 0:
                self._stop_loss_triggered_today = True
                self._since_wakeup_stops += 1
                for sym in list(acc.positions.keys()):
                    q = acc.qty(sym)
                    if q != 0:
                        self._execute_delta(exchange, snap, sym, -q // 2 or (-1 if q > 0 else 1), urgency="URGENT", max_slice_qty=40)
                return

        if self.v4_mode:
            # v4: LLM directly controls 90% of CTA directional signal (rule-based fallback still works via trend-aware RuleBasedOracle)
            sig = 0.10 * self.last_trend_sig + 0.90 * self.directive.target_ratio
            if self.directive.risk_mode == "DEFENSIVE":
                sig *= 0.45
            elif self.directive.risk_mode == "OPPORTUNISTIC":
                sig = float(max(-1.0, min(1.0, sig * 1.15)))
        else:
            sig = 0.72 * self.last_trend_sig + 0.28 * self.directive.target_ratio
            if self.directive.risk_mode == "DEFENSIVE":
                sig *= 0.45

        vol = max(0.18, snap.realized_vol_20d)
        lev = min(self.max_leverage, self.target_vol / vol * 2.1)
        total_contracts = (eq * lev) / max(1000.0, m1_p * MULTIPLIER)
        total_contracts *= self.participation_factor(snap.day_idx)

        slot_dtes = {
            s: snap.contracts[snap.slot_to_symbol[s]].dte
            for s in active_slots
            if s in snap.slot_to_symbol and snap.slot_to_symbol[s] in snap.contracts
        }
        suite_w = None
        if any(s.startswith("G1_") for s in active_slots):
            g2s = max(0.15, min(0.85, snap.gen2_market_share))
            suite_w = {"G1_": 1.0 - g2s, "G2_": g2s}
        slot_weights = distribute_bucket_weights(self.directive.tenor_weights, active_slots, slot_dtes, suite_weights=suite_w)

        for slot in active_slots:
            sym = snap.slot_to_symbol.get(slot)
            if not sym or sym not in snap.contracts:
                continue
            cs = snap.contracts[sym]
            target_q = int(round(sig * total_contracts * slot_weights.get(slot, 0.0)))
            if cs.dte <= 2:
                target_q = 0
            delta = target_q - acc.qty(sym)
            if abs(delta) >= 4:
                frac = 0.40 if fresh_major else 0.25
                sd = int(round(delta * frac))
                self._execute_delta(
                    exchange, snap, sym, sd if sd != 0 else (4 if delta > 0 else -4),
                    urgency=urg, max_slice_qty=42, execution_style=self.directive.execution_style,
                )


class RetailTraderAgent(BaseAgent):
    """Legacy v3 heterogeneous noise / behavioral trader (kept for v3 backward compatibility)."""

    def __init__(
        self,
        agent_id: str,
        init_futures_cash: float,
        rng: np.random.Generator,
        subtype: str,              # MOMENTUM | HYPE | CONTRARIAN
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=agent_id,
            role=AgentRole.RETAIL,
            persona=f"Retail trader ({subtype})",
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=False,
        )
        self.subtype = subtype
        self.pref_leverage = float(rng.uniform(2.8, 5.4))
        self.herd_weight = float(rng.uniform(0.25, 0.65))
        self.stop_loss_pct = float(rng.uniform(0.08, 0.20))
        self.trade_prob = float(rng.uniform(0.14, 0.32))
        r = float(rng.random())
        self.fav_slot = "M1" if r < 0.70 else ("M2" if r < 0.95 else "Q1")
        self.m1_hist: Deque[float] = deque(maxlen=15)
        self._last_day = -1
        self._entry_ref: float = 0.0

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        acc = exchange.accounts[self.agent_id]
        if not self.active or acc.is_bankrupt:
            return
        m1_sym = snap.slot_to_symbol.get("M1")
        if not m1_sym or m1_sym not in snap.contracts:
            return
        m1_p = snap.contracts[m1_sym].mark_price / SCALE
        if snap.day_idx != self._last_day:
            self.m1_hist.append(m1_p)
            self._last_day = snap.day_idx

        if snap.contracts[m1_sym].dte <= 1 and acc.qty(m1_sym) != 0 and float(self.rng.random()) < 0.75:
            self._execute_delta(exchange, snap, m1_sym, -acc.qty(m1_sym), urgency="URGENT", max_slice_qty=20)
            return

        sym = snap.slot_to_symbol.get(self.fav_slot)
        if not sym or sym not in snap.contracts:
            return
        cs = snap.contracts[sym]
        cur_q = acc.qty(sym)
        p_now = cs.mark_price / SCALE

        if cur_q != 0 and self._entry_ref > 0:
            ret_since = (p_now / self._entry_ref - 1.0) * (1 if cur_q > 0 else -1)
            if ret_since < -self.stop_loss_pct:
                self._execute_delta(exchange, snap, sym, -cur_q, urgency="URGENT", max_slice_qty=25)
                self._entry_ref = 0.0
                return

        if float(self.rng.random()) > self.trade_prob:
            return

        ret5 = (m1_p / self.m1_hist[-6] - 1.0) if len(self.m1_hist) >= 6 else 0.0
        noise = float(self.rng.normal(0.0, 0.28))
        if self.subtype == "MOMENTUM":
            sig = 8.0 * ret5 + self.herd_weight * snap.retail_sentiment + 0.35 * self.signal_short + noise
        elif self.subtype == "HYPE":
            sig = 1.25 * self.signal_short + 0.65 * self.signal_far + self.herd_weight * snap.retail_sentiment + noise
        else:  # CONTRARIAN
            sig = -6.5 * ret5 + 0.25 * self.signal_short + 0.2 * noise

        sig = float(max(-1.0, min(1.0, sig)))
        eq = max(0.0, exchange.equity(self.agent_id) / SCALE)
        max_q = int((eq * self.pref_leverage) / max(1000.0, p_now * MULTIPLIER) * self.participation_factor(snap.day_idx))
        target_q = int(round(sig * max_q)) if abs(sig) > 0.28 else 0
        delta = target_q - cur_q
        if abs(delta) >= 1:
            self._execute_delta(exchange, snap, sym, delta, urgency="NORMAL", max_slice_qty=12)
            if cur_q == 0 and acc.qty(sym) != 0:
                self._entry_ref = p_now
