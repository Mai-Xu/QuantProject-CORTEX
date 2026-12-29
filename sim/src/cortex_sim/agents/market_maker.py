"""Avellaneda-Stoikov + order-flow toxicity-aware Market Maker (v3 + v4 + v4.3 multi-slot, capital-conserved & closing replenishment)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..exchange import Exchange
from ..types import (
    AgentRole,
    MarketSnapshot,
    OrderType,
    SCALE,
    SPREAD_PAIRS,
    Side,
    TENOR_SLOTS,
    TICK_SIZE,
    round_to_tick,
    usd_to_micro,
)
from .base import BaseAgent


def _slot_bucket_key(slot: str, dte: int) -> str:
    bare = slot[3:] if (len(slot) > 3 and slot[2] == "_" and slot[0] == "G") else slot
    if bare == "M1":
        return "M1"
    if bare == "M2":
        return "M2"
    if bare == "Q1" or (bare.startswith("M") and dte <= 135):
        return "Q1"
    if bare == "Q2" or (bare.startswith("M") and dte <= 215):
        return "Q2"
    return "Q3"


class MarketMakerAgent(BaseAgent):
    """Provides continuous 2-sided multi-level liquidity across outright contracts and native calendar spreads."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        init_futures_cash: float,
        rng: np.random.Generator,
        base_half_spread_bps: float = 18.0,
        inv_skew_gamma: float = 0.00055,
        max_inv_per_tenor: int = 160,
        quote_size_by_slot: Dict[str, int] | None = None,
        vol_withdraw_thresh: float = 0.85,
        toxicity_sensitivity: float = 1.6,
        dd_retrench_thresh: float = 0.045,
        dd_halt_thresh: float = 0.085,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.MARKET_MAKER,
            persona="Competitive electronic market maker earning bid-ask spread and maker rebates.",
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=False,
        )
        self.base_half_spread_bps = base_half_spread_bps
        self.inv_skew_gamma = inv_skew_gamma
        self.max_inv_per_tenor = max_inv_per_tenor
        self.quote_size_by_slot = quote_size_by_slot or {"M1": 35, "M2": 32, "Q1": 28, "Q2": 22, "Q3": 16}
        self.vol_withdraw_thresh = vol_withdraw_thresh
        self.toxicity_sensitivity = toxicity_sensitivity
        self.dd_retrench_thresh = dd_retrench_thresh
        self.dd_halt_thresh = dd_halt_thresh
        self.halt_until_day: int = -1
        self.halt_days_count: int = 0
        self.current_override: Dict[str, Any] = {}
        self._last_res_prices: Dict[str, float] = {}
        self._last_half_spreads: Dict[str, float] = {}

    def _expected_m1_settlement(self, snap: MarketSnapshot, dte: int, ref_spot: float) -> float:
        if dte >= 5 or not snap.spot_history:
            return ref_spot
        if abs(ref_spot - snap.spot_index) > 1e-4:
            # Split-model GEN1/GEN2 contract settles on its own spot index
            return ref_spot
        known_k = max(0, 4 - dte)
        known = snap.spot_history[-known_k:] if known_k > 0 else []
        rem = 5 - len(known)
        return (sum(known) + rem * snap.spot_index) / 5.0

    def _suite_ref_spot(self, snap: MarketSnapshot, slot: str) -> float:
        if slot.startswith("G1_") and snap.gen1_spot_index is not None:
            return snap.gen1_spot_index
        if slot.startswith("G2_") and snap.gen2_spot_norm_index is not None:
            return snap.gen2_spot_norm_index
        return snap.spot_index

    def _suite_liquidity_scale(self, snap: MarketSnapshot, slot: str, n_active: int) -> float:
        """Conserve MM balance sheet across contract fragmentation & GEN1/GEN2 market share migration!"""
        # Base curve-fragmentation conservation: total MM capital is fixed regardless of how many contracts are listed.
        # 5 contracts -> 1.0x; 8 contracts (sparse 24m) -> ~0.82x; 24 contracts (dense monthly) -> ~0.35x per contract!
        frag_scale = 1.0 if n_active <= 5 else max(0.28, (5.5 / float(n_active)) ** 0.85)
        if slot.startswith("G1_"):
            # GEN1 liquidity naturally thins as market share migrates to GEN2 (single-model obsolescence curse!)
            g1_share = max(0.22, 1.0 - snap.gen2_market_share)
            return frag_scale * (0.45 + 1.10 * g1_share)
        if slot.startswith("G2_"):
            # GEN2 starts cold & illiquid in 2023-2024 before ramping in 2025-2026!
            g2_share = max(0.08, snap.gen2_market_share)
            return frag_scale * (0.28 + 1.35 * g2_share)
        return frag_scale

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        exchange.cancel_all_for_agent(self.agent_id)
        if not self.active or exchange.accounts[self.agent_id].is_bankrupt:
            return

        dd_size_mult = 1.0
        dd_spread_mult = 1.0
        if self.v4_mode:
            eq = exchange.equity(self.agent_id) / SCALE
            im_m, _ = exchange.position_margins(self.agent_id)
            mm_im_util = (im_m / SCALE) / max(1.0, eq)
            self.peak_equity_usd = max(self.peak_equity_usd, eq)
            dd = (eq - self.peak_equity_usd) / max(1.0, self.peak_equity_usd)
            if snap.day_idx < self.halt_until_day:
                if snap.slice_idx == 0:
                    self.halt_days_count += 1
                acc = exchange.accounts[self.agent_id]
                for sym in list(acc.positions.keys()):
                    q = acc.qty(sym)
                    if abs(q) >= 8:
                        self._execute_delta(exchange, snap, sym, -q // 4 or (-q), urgency="NORMAL", max_slice_qty=22)
                if self.agent_id != "MM_ALPHA":
                    return
                dd_size_mult = 0.22
                dd_spread_mult = 2.60
            elif dd < -self.dd_halt_thresh or mm_im_util > 0.72:
                self.halt_until_day = snap.day_idx + 4
                self.peak_equity_usd = max(eq * 1.03, self.peak_equity_usd * 0.94)
                if self.agent_id != "MM_ALPHA":
                    return
                dd_size_mult = 0.22
                dd_spread_mult = 2.60
            elif dd < -self.dd_retrench_thresh or mm_im_util > 0.55:
                dd_size_mult = 0.45
                dd_spread_mult = 1.65

        ov = self.current_override or {}
        ov_spread = max(0.9, min(2.0, float(ov.get("spread_mult", 1.0))))
        ov_size = max(0.45, min(1.3, float(ov.get("size_mult", 1.0))))
        ov_inv = max(0.50, min(1.2, float(ov.get("inventory_cap_mult", 1.0))))
        halted_slots = {s for s in ov.get("halted_slots", ()) if s not in ("M1", "G1_M1", "G2_M1")}

        vol = max(0.15, snap.realized_vol_20d)
        vol_mult = 1.0 + max(0.0, (vol - 0.28) * 2.2)
        withdraw_scale = 0.28 if vol > self.vol_withdraw_thresh else (0.60 if vol > self.vol_withdraw_thresh * 0.78 else 1.0)
        participation = self.participation_factor(snap.day_idx)

        active_slots = list(snap.active_slots or TENOR_SLOTS)
        n_active = len(active_slots)

        # Group slots by suite prefix for cross-tenor interpolation
        by_suite: Dict[str, List[str]] = {}
        for s in active_slots:
            pref = s[:3] if (len(s) > 3 and s[2] == "_" and s[0] == "G") else ""
            by_suite.setdefault(pref, []).append(s)

        marks = {
            slot: snap.contracts[sym].mark_price / SCALE
            for slot, sym in snap.slot_to_symbol.items()
            if sym in snap.contracts
        }
        res_prices: Dict[str, float] = {}
        half_spreads_by_slot: Dict[str, float] = {}
        inv_frac_by_slot: Dict[str, float] = {}

        for pref, suite_slots in by_suite.items():
            m1_slot = suite_slots[0]
            m1_usd = marks.get(m1_slot, self._suite_ref_spot(snap, m1_slot))
            for idx, slot in enumerate(suite_slots):
                if slot in halted_slots and self.agent_id != "MM_ALPHA":
                    continue
                sym = snap.slot_to_symbol.get(slot)
                if not sym or sym not in snap.contracts:
                    continue
                cs = snap.contracts[sym]
                bkey = _slot_bucket_key(slot, cs.dte)
                base_sz = self.quote_size_by_slot.get(bkey, 16)
                if base_sz <= 0:
                    continue

                cap_scale = self._suite_liquidity_scale(snap, slot, n_active)
                # Fragmentation spread penalty: thinner fragmented books require wider bid-ask spreads to cover adverse selection
                frag_spread_mult = 1.0 if cap_scale >= 0.85 else min(2.3, 1.0 / (cap_scale ** 0.55))

                q_inv = exchange.accounts[self.agent_id].qty(sym)
                mark_usd = cs.mark_price / SCALE
                s_now = self._suite_ref_spot(snap, slot)
                bare = slot[3:] if pref else slot

                if bare == "M1" and cs.dte <= 6:
                    exp_s = self._expected_m1_settlement(snap, cs.dte, s_now)
                    w_pull = 0.35 + 0.57 * max(0.0, (6 - cs.dte) / 6.0)
                    fair = (1.0 - w_pull) * mark_usd + w_pull * exp_s
                elif self.enable_microstructure_v4:
                    live_ref = cs.mid_price / SCALE
                    last_ref = (cs.last_trade / SCALE) if cs.last_trade is not None else mark_usd
                    raw_rel_basis = abs(live_ref - s_now) / max(0.5, s_now)
                    spot_w = 0.04 if raw_rel_basis < 0.09 else min(0.26, 0.04 + (raw_rel_basis - 0.09) * 1.25)
                    fair = (1.0 - spot_w) * (0.55 * live_ref + 0.35 * last_ref + 0.10 * mark_usd) + spot_w * s_now
                    if 0 < idx < len(suite_slots) - 1:
                        prev_s = suite_slots[idx - 1]
                        next_s = suite_slots[idx + 1]
                        psym = snap.slot_to_symbol.get(prev_s)
                        nsym = snap.slot_to_symbol.get(next_s)
                        if psym in snap.contracts and nsym in snap.contracts:
                            d0 = max(1, snap.contracts[psym].dte)
                            d1 = max(1, cs.dte)
                            d2 = max(d0 + 1, snap.contracts[nsym].dte)
                            w_i = max(0.0, min(1.0, (d1 - d0) / float(d2 - d0)))
                            interp_p = marks.get(prev_s, m1_usd) * (1.0 - w_i) + marks.get(next_s, m1_usd) * w_i
                            # Stronger curve interpolation for zero-volume back months so marks never drift into artifacts
                            w_curve = 0.25 if (cs.daily_volume == 0 and idx >= 2) else 0.10
                            fair = (1.0 - w_curve) * fair + w_curve * interp_p
                    elif idx > 0:
                        prev_p = marks.get(suite_slots[idx - 1], m1_usd)
                        w_prev = 0.18 if (cs.daily_volume == 0 and idx >= 2) else 0.06
                        fair = (1.0 - w_prev) * fair + w_prev * prev_p
                else:
                    fair = 0.80 * mark_usd + 0.08 * (cs.ema_price / SCALE) + 0.12 * s_now
                    if idx > 0:
                        prev_p = marks.get(suite_slots[idx - 1], m1_usd)
                        fair = 0.90 * fair + 0.10 * prev_p

                fair = max(s_now * 0.60, min(s_now * 1.42, fair))
                fair *= 1.0 + float(self.rng.normal(0.0, 0.0003))

                tox = abs(cs.signed_volume) / max(30.0, float(cs.daily_volume + 20.0))
                tox_mult = 1.0 + self.toxicity_sensitivity * (tox ** 1.5)
                # Maturity risk scales smoothly with DTE (~1.0x front -> ~2.4x at 24m)
                tenor_mult = 1.0 + 0.22 * min(6.5, cs.dte / 65.0)
                dte_mult = 1.45 if cs.dte <= 3 else 1.0

                eff_max_inv = max(14.0, float(self.max_inv_per_tenor) * participation * ov_inv * cap_scale)
                inv_frac = q_inv / eff_max_inv
                inv_spread_mult = 1.0 + 1.8 * (abs(inv_frac) ** 1.5)

                slot_halt_widener = 2.4 if (slot in halted_slots) else 1.0
                slot_halt_sz = 0.25 if (slot in halted_slots) else 1.0

                half_spread = (
                    fair
                    * (self.base_half_spread_bps / 10_000.0)
                    * vol_mult
                    * tox_mult
                    * tenor_mult
                    * dte_mult
                    * inv_spread_mult
                    * dd_spread_mult
                    * ov_spread
                    * slot_halt_widener
                    * frag_spread_mult
                )
                half_spread = max(0.01, min(fair * 0.070, half_spread))

                skew_pct = max(-0.028, min(0.028, -self.inv_skew_gamma * q_inv * (0.8 + 0.9 * vol) * (1.0 + 0.10 * min(6.0, idx))))
                flow_coef = 0.0055 if self.enable_microstructure_v4 else 0.0022
                flow_lean = flow_coef * (cs.signed_volume / max(35.0, float(cs.daily_volume + 35.0))) * fair
                res_price = fair * (1.0 + skew_pct) + flow_lean
                res_prices[slot] = res_price
                half_spreads_by_slot[slot] = half_spread
                inv_frac_by_slot[slot] = inv_frac

                if self.v4_mode and abs(inv_frac) > 0.95 and abs(q_inv) >= 6:
                    bleed = int(round(-q_inv * 0.18))
                    if bleed != 0:
                        exchange.submit_order(
                            self.agent_id, sym, Side.BUY if bleed > 0 else Side.SELL,
                            min(abs(bleed), 25), OrderType.IOC,
                            price=cs.limit_up if bleed > 0 else cs.limit_down,
                            reduce_only=True,
                        )

                collar_band = max(TICK_SIZE * 4, round_to_tick(int(cs.mark_price * 0.072), TICK_SIZE))
                safe_lo = max(cs.limit_down, cs.mark_price - collar_band)
                safe_hi = min(cs.limit_up, cs.mark_price + collar_band)

                for lvl in range(3):
                    lvl_off = half_spread * (1.0 + 1.15 * lvl)
                    lvl_sz = max(
                        2,
                        int(
                            round(
                                base_sz
                                * cap_scale
                                * withdraw_scale
                                * participation
                                * dd_size_mult
                                * ov_size
                                * slot_halt_sz
                                * (0.65 if lvl == 0 else (0.95 if lvl == 1 else 1.25))
                            )
                        ),
                    )
                    bid_p = round_to_tick(usd_to_micro(res_price - lvl_off), TICK_SIZE)
                    ask_p = round_to_tick(usd_to_micro(res_price + lvl_off), TICK_SIZE)
                    bid_p = max(safe_lo, min(safe_hi - TICK_SIZE, bid_p))
                    ask_p = max(safe_lo + TICK_SIZE, min(safe_hi, ask_p))
                    if ask_p <= bid_p:
                        ask_p = min(safe_hi, bid_p + TICK_SIZE)

                    if inv_frac < 0.85 or (self.agent_id == "MM_ALPHA" and lvl == 2):
                        b_scale = max(0.15, 1.0 - max(0.0, inv_frac))
                        b_sz = max(2, int(round(lvl_sz * b_scale)))
                        exchange.submit_order(self.agent_id, sym, Side.BUY, b_sz, OrderType.POST_ONLY, price=bid_p, reduce_only=(q_inv < 0 and inv_frac <= -0.85))
                    if inv_frac > -0.85 or (self.agent_id == "MM_ALPHA" and lvl == 2):
                        a_scale = max(0.15, 1.0 - max(0.0, -inv_frac))
                        a_sz = max(2, int(round(lvl_sz * a_scale)))
                        exchange.submit_order(self.agent_id, sym, Side.SELL, a_sz, OrderType.POST_ONLY, price=ask_p, reduce_only=(q_inv > 0 and inv_frac >= 0.85))

        self._last_res_prices = res_prices
        self._last_half_spreads = half_spreads_by_slot

        # Native Calendar Spread Market Making across active spread pairs
        if self.enable_native_spreads and snap.spread_books:
            active_pairs = getattr(exchange, "active_spread_pairs", SPREAD_PAIRS)
            for pair_id, nslot, fslot in active_pairs:
                if pair_id not in snap.spread_books:
                    continue
                if nslot in halted_slots or fslot in halted_slots:
                    continue
                if nslot not in res_prices or fslot not in res_prices:
                    continue
                inv_n = inv_frac_by_slot.get(nslot, 0.0)
                inv_f = inv_frac_by_slot.get(fslot, 0.0)
                if abs(inv_n) > 0.78 or abs(inv_f) > 0.78:
                    continue
                cap_scale = self._suite_liquidity_scale(snap, nslot, n_active)
                fair_sp = res_prices[nslot] - res_prices[fslot]
                leg_sp_avg = 0.5 * (half_spreads_by_slot.get(nslot, 0.02) + half_spreads_by_slot.get(fslot, 0.02))
                sp_half = max(0.015, min(0.12, leg_sp_avg * 0.65 * ov_spread))
                sp_sz = max(3, int(round(16 * cap_scale * withdraw_scale * participation * dd_size_mult * ov_size)))
                for lvl in range(2):
                    off = sp_half * (1.0 + 1.0 * lvl)
                    s_bid = round_to_tick(usd_to_micro(fair_sp - off), TICK_SIZE)
                    s_ask = round_to_tick(usd_to_micro(fair_sp + off), TICK_SIZE)
                    if s_ask <= s_bid:
                        s_ask = s_bid + TICK_SIZE
                    if inv_n < 0.70 and inv_f > -0.70:
                        exchange.submit_spread_order(self.agent_id, pair_id, Side.BUY, sp_sz, OrderType.POST_ONLY, spread_price=s_bid)
                    if inv_n > -0.70 and inv_f < 0.70:
                        exchange.submit_spread_order(self.agent_id, pair_id, Side.SELL, sp_sz, OrderType.POST_ONLY, spread_price=s_ask)

    def replenish_closing_quotes(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        """v4.3 post-flow conditional replenishment: re-seed thin passive closing quotes ONLY on empty sides, respecting inventory & halt guards."""
        if not self.v43_realism or not self.active or exchange.accounts[self.agent_id].is_bankrupt:
            return
        if snap.day_idx < self.halt_until_day and self.agent_id != "MM_ALPHA":
            return
        ov = self.current_override or {}
        halted_slots = {s for s in ov.get("halted_slots", ()) if s not in ("M1", "G1_M1", "G2_M1")}
        active_slots = list(snap.active_slots or TENOR_SLOTS)
        n_active = len(active_slots)

        for slot in active_slots:
            if slot in halted_slots and self.agent_id != "MM_ALPHA":
                continue
            sym = snap.slot_to_symbol.get(slot)
            if not sym or sym not in exchange.books:
                continue
            book = exchange.books[sym]
            bb, ba = book.best_bid(), book.best_ask()
            if bb is not None and ba is not None:
                continue
            # Only replenish the missing side, respecting inventory cap & collar
            q_inv = exchange.accounts[self.agent_id].qty(sym)
            cap_scale = self._suite_liquidity_scale(snap, slot, n_active)
            eff_max_inv = max(14.0, float(self.max_inv_per_tenor) * cap_scale)
            inv_frac = q_inv / eff_max_inv
            res_p = self._last_res_prices.get(slot, book.mark_price / SCALE)
            h_sp = max(0.02, self._last_half_spreads.get(slot, 0.03) * 1.45)
            collar_band = max(TICK_SIZE * 4, round_to_tick(int(book.mark_price * 0.072), TICK_SIZE))
            safe_lo = max(book.limit_down, book.mark_price - collar_band)
            safe_hi = min(book.limit_up, book.mark_price + collar_band)
            sz = max(3, int(round(8 * cap_scale)))

            if bb is None and (inv_frac < 0.92 or self.agent_id == "MM_ALPHA"):
                ref_hi = (ba - TICK_SIZE) if ba is not None else safe_hi
                bid_p = round_to_tick(usd_to_micro(res_p - h_sp), TICK_SIZE)
                bid_p = max(safe_lo, min(ref_hi, bid_p))
                if ba is None or bid_p < ba:
                    exchange.submit_order(self.agent_id, sym, Side.BUY, sz, OrderType.POST_ONLY, price=bid_p)
            if ba is None and (inv_frac > -0.92 or self.agent_id == "MM_ALPHA"):
                ref_lo = (bb + TICK_SIZE) if bb is not None else safe_lo
                ask_p = round_to_tick(usd_to_micro(res_p + h_sp), TICK_SIZE)
                ask_p = max(ref_lo, min(safe_hi, ask_p))
                if bb is None or ask_p > bb:
                    exchange.submit_order(self.agent_id, sym, Side.SELL, sz, OrderType.POST_ONLY, price=ask_p)
