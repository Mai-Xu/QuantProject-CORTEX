"""Near-expiry convergence, native calendar-spread/butterfly, and redemption-constrained statistical arbitrageurs (v4.3)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..exchange import Exchange
from ..types import AgentRole, MarketSnapshot, SCALE, SPREAD_PAIRS, TENOR_SLOTS
from .base import BaseAgent


class ArbitrageurAgent(BaseAgent):
    """High-speed arbitrageur with CONVERGENCE and SPREAD modes (multi-slot & non-storable DTE discipline in v4.3)."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        init_futures_cash: float,
        rng: np.random.Generator,
        mode: str = "CONVERGENCE",
        max_pos: int = 320,
        entry_thresh: float = 0.014,
        redemption_dd: float = 0.99,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.ARBITRAGEUR,
            persona=f"Systematic quantitative arbitrageur ({mode}).",
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=False,
        )
        self.mode = mode
        self.max_pos = max_pos
        self.entry_thresh = entry_thresh
        self.redemption_dd = redemption_dd
        self.in_redemption_freeze: bool = False
        self.freeze_days: int = 0
        self.current_override: Dict[str, Any] = {}

    def _expected_settlement(self, snap: MarketSnapshot, dte: int, ref_spot: float) -> float:
        if abs(ref_spot - snap.spot_index) > 1e-4 or not snap.spot_history:
            return ref_spot
        if dte >= 5:
            s_now = snap.spot_index
            s_prev = snap.spot_history[-4] if len(snap.spot_history) >= 4 else s_now
            drift = (s_now - s_prev) * 0.25 * min(1.0, dte / 10.0)
            return s_now + drift
        known_k = max(0, 4 - dte)
        known = snap.spot_history[-known_k:] if known_k > 0 else []
        rem = 5 - len(known)
        return (sum(known) + rem * snap.spot_index) / 5.0

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        acc = exchange.accounts[self.agent_id]
        if not self.active or acc.is_bankrupt:
            return
        if self.v4_mode:
            exchange.cancel_all_for_agent(self.agent_id)
        eq = exchange.equity(self.agent_id) / SCALE
        self.peak_equity_usd = max(self.peak_equity_usd, eq)
        dd = (eq - self.peak_equity_usd) / max(1.0, self.peak_equity_usd)

        if dd < -self.redemption_dd:
            self.in_redemption_freeze = True
            self.freeze_days += 1
            for sym in list(acc.positions.keys()):
                q = acc.qty(sym)
                if q != 0:
                    self._execute_delta(exchange, snap, sym, -q, urgency="URGENT", max_slice_qty=45)
            return
        if self.in_redemption_freeze and dd > -self.redemption_dd * 0.5:
            self.in_redemption_freeze = False

        ov = self.current_override or {}
        ov_size = max(0.45, min(1.3, float(ov.get("size_mult", 1.0))))
        halted_slots = {s for s in ov.get("halted_slots", ()) if s not in ("M1", "M2", "G1_M1", "G1_M2", "G2_M1", "G2_M2")}

        active_slots = list(snap.active_slots or TENOR_SLOTS)
        suite_prefixes = ("G1_", "G2_") if any(s.startswith("G1_") for s in active_slots) else ("",)
        cap_ramped = self.max_pos * self.participation_factor(snap.day_idx) * ov_size / float(len(suite_prefixes))

        if self.mode == "CONVERGENCE":
            for pref in suite_prefixes:
                ref_s = snap.spot_index
                if pref == "G1_" and snap.gen1_spot_index is not None:
                    ref_s = snap.gen1_spot_index
                elif pref == "G2_" and snap.gen2_spot_norm_index is not None:
                    ref_s = snap.gen2_spot_norm_index
                for bare in ("M1", "M2"):
                    slot = f"{pref}{bare}"
                    if slot in halted_slots:
                        continue
                    sym = snap.slot_to_symbol.get(slot)
                    if not sym or sym not in snap.contracts:
                        continue
                    cs = snap.contracts[sym]
                    exp_s = self._expected_settlement(snap, cs.dte, ref_s) if bare == "M1" else ref_s
                    mid = cs.mid_price / SCALE
                    basis_pct = (mid - exp_s) / max(0.5, exp_s)
                    if bare == "M1":
                        if self.v43_realism:
                            # v4.3 non-storable discipline: aggressive convergence ONLY inside settlement window (DTE<=8);
                            # outside DTE>8, wide 6.5% band lets forward-looking Macro/CTA price fundamental shocks!
                            thresh = 0.005 if cs.dte <= 4 else (0.014 if cs.dte <= 8 else 0.065)
                            cap_pos = int(round(cap_ramped * (1.0 if cs.dte <= 8 else 0.45)))
                        else:
                            thresh = 0.005 if cs.dte <= 4 else (0.012 if cs.dte <= 10 else 0.025)
                            cap_pos = int(round(cap_ramped))
                    else:
                        thresh = 0.11 if self.v43_realism else (0.09 if self.v4_mode else 0.12)
                        cap_pos = int(round(cap_ramped * (0.45 if self.v43_realism else (0.60 if self.v4_mode else 0.45))))

                    if abs(basis_pct) > thresh:
                        scale = min(1.0, (abs(basis_pct) - thresh) / 0.055)
                        dte_boost = 1.35 if (bare == "M1" and cs.dte <= 5) else (1.15 if (self.v4_mode and abs(basis_pct) > 0.09) else 0.85)
                        target = int(round((-1.0 if basis_pct > 0 else 1.0) * cap_pos * scale * dte_boost))
                        delta = target - acc.qty(sym)
                        if abs(delta) >= 5:
                            large_disloc = self.v4_mode and abs(basis_pct) > 0.12
                            frac = 0.48 if (cs.dte <= 4 or large_disloc) else (0.30 if self.v4_mode else 0.22)
                            sd = int(round(delta * frac))
                            urg = "URGENT" if ((bare == "M1" and cs.dte <= 3) or (self.v4_mode and abs(basis_pct) > 0.16)) else "NORMAL"
                            slice_cap = 75 if large_disloc else (55 if self.v4_mode else 45)
                            self._execute_delta(exchange, snap, sym, sd if sd != 0 else (5 if delta > 0 else -5), urgency=urg, max_slice_qty=slice_cap)
                    elif abs(basis_pct) < thresh * 0.35 and acc.qty(sym) != 0:
                        self._execute_delta(exchange, snap, sym, -acc.qty(sym) // 3, urgency="NORMAL", max_slice_qty=25)
            return

        # CALENDAR_SPREAD / STAT_ARB: trade butterfly kinks across each active asset suite
        by_suite: Dict[str, List[str]] = {}
        for s in active_slots:
            pref = s[:3] if (len(s) > 3 and s[2] == "_" and s[0] == "G") else ""
            by_suite.setdefault(pref, []).append(s)

        for pref, suite_slots in by_suite.items():
            syms = [snap.slot_to_symbol.get(s) for s in suite_slots]
            if len(syms) < 3 or any(s is None or s not in snap.contracts for s in syms):
                continue
            mids = [snap.contracts[s].mid_price / SCALE for s in syms]
            dtes = [max(1, snap.contracts[s].dte) for s in syms]
            pair_list = [f"{suite_slots[k]}-{suite_slots[k + 1]}" for k in range(len(suite_slots) - 1)]
            # Conserve spread-arb risk per pair when curve is fragmented across many monthly contracts
            pair_scale = min(1.0, 5.0 / float(len(suite_slots)))

            if self.enable_native_spreads and snap.spread_books:
                targets = {s: acc.qty(s) for s in syms}
                any_signal = False
                exit_thresh = self.entry_thresh * 0.35
                bfly_targets = {s: 0 for s in syms}
                active_kink = False

                for i in range(1, len(suite_slots) - 1):
                    if suite_slots[i] in halted_slots:
                        continue
                    w = (dtes[i] - dtes[i - 1]) / max(1, dtes[i + 1] - dtes[i - 1])
                    interp = mids[i - 1] * (1.0 - w) + mids[i + 1] * w
                    kink = (mids[i] - interp) / max(0.5, interp)
                    edge_usd = abs(mids[i] - interp)
                    sb_l = snap.spread_books.get(pair_list[i - 1])
                    sb_r = snap.spread_books.get(pair_list[i])
                    cost_usd = (sb_l.spread_width_usd if sb_l else 0.04) + (sb_r.spread_width_usd if sb_r else 0.04)
                    if abs(kink) > self.entry_thresh and edge_usd > max(0.022, cost_usd * 0.75):
                        active_kink = True
                        any_signal = True
                        sz = int(round(min(1.0, (abs(kink) - self.entry_thresh) / 0.045) * (cap_ramped * 0.52 * pair_scale)))
                        sgn = -1 if kink > 0 else 1
                        bfly_targets[syms[i]] += sgn * sz
                        bfly_targets[syms[i - 1]] -= int(round(sgn * sz * (1.0 - w)))
                        bfly_targets[syms[i + 1]] -= int(round(sgn * sz * w))
                    elif abs(kink) < exit_thresh:
                        any_signal = True

                ann_slope = (mids[-1] - mids[0]) / max(0.5, mids[0]) * (252.0 / max(30, dtes[-1] - dtes[0]))
                if abs(ann_slope) > 0.78:
                    active_kink = True
                    any_signal = True
                    sz = int(round(min(1.0, (abs(ann_slope) - 0.78) / 0.55) * (cap_ramped * 0.30 * pair_scale)))
                    sgn = -1 if ann_slope > 0 else 1
                    bfly_targets[syms[-1]] += sgn * sz
                    bfly_targets[syms[0]] -= sgn * sz

                if not any_signal:
                    continue
                targets = bfly_targets if active_kink else {s: 0 for s in syms}

                deltas = [targets[s] - acc.qty(s) for s in syms]
                cum = 0
                for k, pid in enumerate(pair_list):
                    cum += deltas[k]
                    if pid not in snap.spread_books:
                        continue
                    if abs(cum) >= 8:
                        sd = int(round(cum * 0.24))
                        if sd == 0:
                            sd = 6 if cum > 0 else -6
                        self._execute_spread_delta(exchange, snap, pid, sd, urgency="NORMAL", max_slice_qty=26)
                net_res = sum(acc.qty(s) for s in syms)
                if abs(net_res) >= 12:
                    mid_i = min(2, len(syms) - 1)
                    self._execute_delta(exchange, snap, syms[mid_i], -net_res // 2, urgency="NORMAL", max_slice_qty=18)
                continue

            # Legacy v3 single-leg butterfly path
            targets = {s: 0 for s in syms}
            for i in range(1, len(suite_slots) - 1):
                w = (dtes[i] - dtes[i - 1]) / max(1, dtes[i + 1] - dtes[i - 1])
                interp = mids[i - 1] * (1.0 - w) + mids[i + 1] * w
                kink = (mids[i] - interp) / max(0.5, interp)
                if abs(kink) > self.entry_thresh:
                    sz = int(round(min(1.0, (abs(kink) - self.entry_thresh) / 0.045) * (cap_ramped * 0.45 * pair_scale)))
                    sgn = -1 if kink > 0 else 1
                    targets[syms[i]] += sgn * sz
                    targets[syms[i - 1]] -= int(round(sgn * sz * (1.0 - w)))
                    targets[syms[i + 1]] -= int(round(sgn * sz * w))

            ann_slope = (mids[-1] - mids[0]) / max(0.5, mids[0]) * (252.0 / max(30, dtes[-1] - dtes[0]))
            if abs(ann_slope) > 0.72:
                sz = int(round(min(1.0, (abs(ann_slope) - 0.72) / 0.50) * (cap_ramped * 0.35 * pair_scale)))
                sgn = -1 if ann_slope > 0 else 1
                targets[syms[-1]] += sgn * sz
                targets[syms[0]] -= sgn * sz

            for s in syms:
                delta = targets[s] - acc.qty(s)
                if abs(delta) >= 6:
                    sd = int(round(delta * 0.18))
                    self._execute_delta(exchange, snap, s, sd if sd != 0 else (6 if delta > 0 else -6), urgency="NORMAL", max_slice_qty=24)
