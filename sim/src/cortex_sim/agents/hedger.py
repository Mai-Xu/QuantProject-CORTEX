"""Industrial Hedgers: Neocloud (short hedger w/ debt, CapEx, warehouse collateral & manipulation hooks) and AI Lab (long hedger w/ R&D burn & Crunch Spread)."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..exchange import Exchange
from ..types import (
    AgentRole,
    MULTIPLIER,
    MarketSnapshot,
    SCALE,
    StrategyDirective,
    TENOR_SLOTS,
    distribute_bucket_weights,
    usd_to_micro,
)
from .base import BaseAgent, PhysicalLedger


class NeocloudAgent(BaseAgent):
    """GPU Cloud Provider hedging future compute revenue by selling CX futures."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        persona: str,
        init_futures_cash: float,
        physical: PhysicalLedger,
        rng: np.random.Generator,
        hedge_horizon_months: float = 3.0,
        reserved_share: float = 0.25,
        fixed_opex_per_day: float = 12_000.0,
        target_cash_floor: float = 800_000.0,
        base_hedge_ratio: float = 0.60,
        capex_per_contract_usd: float = 42_000.0,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.NEOCLOUD,
            persona=persona,
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=True,
            physical=physical,
        )
        self.hedge_horizon_months = hedge_horizon_months
        self.reserved_share = reserved_share
        self.fixed_opex_per_day = fixed_opex_per_day
        self.target_cash_floor = target_cash_floor
        self.capex_per_contract_usd = capex_per_contract_usd
        self.reserved_rate_usd = 3.60
        self.directive = StrategyDirective(
            target_ratio=base_hedge_ratio,
            tenor_weights={"M1": 0.10, "M2": 0.30, "Q1": 0.30, "Q2": 0.20, "Q3": 0.10},
        )
        self._daily_rebalance_done = -1
        self._last_covenant_day = -30
        self._last_spot_ref: float = 3.50

    def _use_vm_repo(self) -> bool:
        return self.warehouse_collateral_mode in ("im_plus_vm_repo", "loose_no_haircut")

    def on_eod_physical(
        self,
        day_idx: int,
        spot_true: float,
        power_price: float,
        fed_rate: float,
        credit_spread: float,
        api_price: float,
        utilization: float,
        gen1_spot_true: Optional[float] = None,
        gen2_spot_norm_true: Optional[float] = None,
        giant_withhold_frac: float = 0.0,
        surveillance_fine_usd: float = 0.0,
    ) -> float:
        assert self.physical is not None
        p = self.physical
        if p.is_insolvent:
            p.daily_physical_pnl.append(0.0)
            p.daily_rev_hist.append(0.0)
            p.daily_cost_hist.append(0.0)
            p.daily_int_hist.append(0.0)
            return 0.0

        # Realized physical spot rate reflects true multi-generation fleet mix when multi-gen is active
        if self.gpu_model_regime != "single" and gen1_spot_true is not None and gen2_spot_norm_true is not None:
            g2_w = self.fleet_gen2_share(day_idx)
            eff_spot = (1.0 - g2_w) * gen1_spot_true + g2_w * gen2_spot_norm_true
        else:
            eff_spot = spot_true
        self._last_spot_ref = eff_spot

        # Slowly reprice reserved book toward realized spot (1-year rolling average)
        self.reserved_rate_usd += (eff_spot - self.reserved_rate_usd) / 180.0

        # Endogenous firm-level CapEx scale adjustment (ONLY when DFB is active!)
        capex_cash_today = 0.0
        if self.v4_mode and self.enable_dfb_feedback and abs(self.directive.capex_adjustment) > 1e-4:
            growth = 1.0 + 0.0012 * self.directive.capex_adjustment
            lo_cap = p.init_monthly_gpu_contracts * 0.65
            hi_cap = p.init_monthly_gpu_contracts * 1.45
            old_c = p.monthly_gpu_contracts
            new_c = float(max(lo_cap, min(hi_cap, old_c * growth)))
            delta_c = new_c - old_c
            p.monthly_gpu_contracts = new_c
            # v4.3 realism: expanding GPU clusters actually costs CapEx (25% cash equity + 75% new GPU-backed debt!)
            if self.v43_realism and delta_c > 0.0:
                total_capex = delta_c * self.capex_per_contract_usd
                capex_cash_today = total_capex * 0.25
                p.debt_principal += total_capex * 0.75
                p.cum_capex_cash_spent += capex_cash_today

        daily_hours = (p.monthly_gpu_contracts * MULTIPLIER) / 21.0
        billed_hours = daily_hours * min(1.0, 0.25 + 0.78 * utilization)
        # Dominant cloud giant physical withholding incurs REAL foregone spot revenue!
        wh_cut = max(0.0, min(0.25, float(giant_withhold_frac))) if (self.enable_giant_manipulation and self.agent_id == "NC_GIANT_LOW") else 0.0
        spot_hours = billed_hours * (1.0 - self.reserved_share) * (1.0 - wh_cut)
        res_hours = billed_hours * self.reserved_share
        rev = spot_hours * eff_spot + res_hours * self.reserved_rate_usd

        # Power + colocation/networking + hardware depreciation opex + expensive debt & revolver interest
        power_cost = daily_hours * ((power_price / 1000.0) * 1.45 + 0.42)
        eff_rate = fed_rate + credit_spread + p.debt_spread_extra
        revolver_rate = eff_rate + p.revolver_spread_extra
        repo_rate = fed_rate + 0.015  # secured clearinghouse warehouse-receipt repo rate
        repo_int = (p.warehouse_repo_drawn * repo_rate) / 252.0
        overdraft_arrears = max(0.0, -p.operating_cash) if self.v43_realism else 0.0
        overdraft_int = (overdraft_arrears * (revolver_rate + 0.04)) / 252.0
        interest = (p.debt_principal * eff_rate + p.credit_drawn * revolver_rate) / 252.0 + repo_int + overdraft_int
        scale_ratio = p.monthly_gpu_contracts / max(1.0, p.init_monthly_gpu_contracts)
        opex_today = self.fixed_opex_per_day * (0.65 + 0.35 * scale_ratio)
        fine_today = max(0.0, float(surveillance_fine_usd))
        if fine_today > 0.0:
            p.cum_surveillance_fines += fine_today

        pnl = rev - power_cost - opex_today - interest - fine_today
        # Operating cash reflects operating P&L minus cash equity share of new CapEx
        p.operating_cash += pnl - capex_cash_today
        p.cum_spot_revenue += rev
        p.cum_power_cost += power_cost
        p.cum_interest_paid += interest
        p.cum_warehouse_repo_interest += repo_int
        p.cum_fixed_opex += opex_today
        p.daily_physical_pnl.append(pnl)
        p.daily_rev_hist.append(rev)
        p.daily_cost_hist.append(power_cost + opex_today + capex_cash_today + fine_today)
        p.daily_int_hist.append(interest)
        p.repay_credit_if_excess(self.target_cash_floor)

        if p.operating_cash < 0.0:
            need = -p.operating_cash
            draw = min(p.credit_available, need)
            p.credit_drawn += draw
            p.operating_cash += draw
            if p.operating_cash < -200_000.0:
                p.distressed = True
        elif self.v4_mode and p.distressed and p.operating_cash > self.target_cash_floor * 1.25 and p.credit_drawn < p.credit_limit * 0.45:
            p.distressed = False

        self.private_util_est = float(max(0.25, min(0.98, utilization + self.rng.normal(0.0, 0.015))))
        return pnl

    def _working_margin_floor(self, exchange: Exchange, target_eq: float) -> float:
        """Solvent working-capital margin floor so treasury sweeps NEVER leave the hedger deadlocked with $5k equity."""
        assert self.physical is not None
        if not self.v43_realism:
            return 0.0
        spot_exp = self.physical.monthly_gpu_contracts * (1.0 - self.reserved_share) * self.hedge_horizon_months
        mandate_contracts = spot_exp * max(0.20, self.directive.target_ratio)
        im_rate = 0.15
        if self.warehouse_collateral_mode != "none":
            im_off = 0.92 if self.warehouse_collateral_mode == "loose_no_haircut" else exchange.config.warehouse_im_offset
            im_rate *= max(0.15, 1.0 - im_off * 0.65)
        mandate_im = mandate_contracts * max(1.5, self._last_spot_ref) * MULTIPLIER * im_rate
        floor_cap = min(self.effective_init_capital * 0.65, max(mandate_im * 0.65, self.effective_init_capital * 0.25))
        return max(target_eq, floor_cap)

    def emergency_intraday_margin_transfer(self, exchange: Exchange) -> float:
        if not self.v4_mode or not self.active or self.physical is None:
            return 0.0
        acc = exchange.accounts[self.agent_id]
        if acc.is_bankrupt or self.physical.is_insolvent:
            return 0.0
        im, mm = exchange.position_margins(self.agent_id)
        if mm <= 0:
            return 0.0
        eq = exchange.equity(self.agent_id) / SCALE
        im_u, mm_u = im / SCALE, mm / SCALE
        if eq >= mm_u * 1.15:
            return 0.0
        target_eq = max(mm_u * 1.35, im_u * 1.05)
        need = max(0.0, target_eq - eq)
        cred_fee = 0.0035 if self.v43_realism else 0.0015
        cred_before = self.physical.credit_drawn
        repo_before = self.physical.warehouse_repo_drawn
        reserve_floor = (self.target_cash_floor * 0.85) if self.v43_realism else 0.0
        got, _ = self.physical.pull_intraday_emergency_cash(
            need,
            allow_warehouse_repo=self._use_vm_repo(),
            cred_fee_rate=cred_fee,
            cash_reserve_floor=reserve_floor,
        )
        if got > 1.0:
            exchange.deposit(self.agent_id, usd_to_micro(got))
            self.physical.cum_margin_injected += got
            self.physical.margin_call_days += 1
            self._since_wakeup_mcs += 1
            if self.physical.warehouse_repo_drawn > repo_before + 1.0:
                self.physical.repo_funded_mc_days += 1
        if (self.physical.credit_drawn > cred_before + 1.0) or (got + 10_000.0 < need):
            self.physical.distressed_margin_call_days += 1
        if eq + got < mm_u:
            self.physical.distressed = True
        return got

    def handle_margin_transfer(self, exchange: Exchange) -> None:
        assert self.physical is not None
        acc = exchange.accounts[self.agent_id]
        if not self.active or acc.is_bankrupt or self.physical.is_insolvent:
            return
        eq = exchange.equity(self.agent_id) / SCALE
        im, mm = exchange.position_margins(self.agent_id)
        im_u, mm_u = im / SCALE, mm / SCALE
        buf_ratio = self.directive.margin_buffer_ratio
        if self.v4_mode and self.directive.risk_mode == "DEFENSIVE":
            buf_ratio = max(buf_ratio, 0.50)
        if self.v43_realism and self.warehouse_collateral_mode in ("im_only", "im_plus_vm_repo"):
            # Prudent treasury keeps daily variation-margin cushion proportional to unoffset notional volatility,
            # freeing 75% of base cash IM without stripping daily MTM working buffer (unlike reckless loose_no_haircut!)
            short_notional = sum(
                abs(p.qty) * (exchange.books[s].mark_price / SCALE) * MULTIPLIER
                for s, p in acc.positions.items()
                if p.qty < 0 and s in exchange.books
            )
            vm_cushion = buf_ratio * max(im_u, 0.15 * short_notional)
            target_eq = im_u + vm_cushion
        else:
            target_eq = im_u * (1.0 + buf_ratio)
        work_floor = self._working_margin_floor(exchange, target_eq)

        # 1) Mandatory margin call / negative-equity coverage
        if (eq < 0.0) or (im_u > 0 and (eq < im_u * 1.05 or eq < mm_u * 1.35)):
            need = max(0.0, max(target_eq, 250_000.0 if eq < 0.0 else 0.0) - eq)
            cred_before = self.physical.credit_drawn
            repo_before = self.physical.warehouse_repo_drawn
            reserve_floor = (self.target_cash_floor * 0.85) if self.v43_realism else 0.0
            got = self.physical.pull_cash(
                need,
                allow_warehouse_repo=self._use_vm_repo(),
                cash_reserve_floor=reserve_floor,
            )
            if got > 1.0:
                exchange.deposit(self.agent_id, usd_to_micro(got))
                self.physical.cum_margin_injected += got
            if eq < im_u or eq < 0.0:
                self.physical.margin_call_days += 1
                self._since_wakeup_mcs += 1
                if self.physical.warehouse_repo_drawn > repo_before + 1.0:
                    self.physical.repo_funded_mc_days += 1
                if (self.physical.credit_drawn > cred_before + 1.0) or (got + 10_000.0 < need):
                    self.physical.distressed_margin_call_days += 1
            if got + 10_000.0 < (max(im_u, 0.0) - eq):
                self.physical.distressed = True
        # 2) v4.3 Treasury Liquidity Recall: if operating cash is below floor or expensive revolver is drawn,
        # recall unencumbered excess exchange margin above safe working requirement to pay operating bills / debt!
        elif (
            self.v43_realism
            and (self.physical.operating_cash < self.target_cash_floor * 0.60 or self.physical.credit_drawn > 1.0)
            and eq > max(target_eq * 1.15, mm_u * 1.50) + 25_000.0
        ):
            safe_keep = max(
                target_eq * 1.15,
                mm_u * 1.50,
                0.0 if self.physical.operating_cash < 0.0 else min(work_floor * 0.70, max(target_eq * 1.20, 200_000.0)),
            )
            cash_need = max(0.0, self.target_cash_floor * 0.75 - self.physical.operating_cash) + self.physical.credit_drawn
            recall = min(max(0.0, eq - safe_keep), cash_need)
            if recall > 10_000.0:
                withdrawn = exchange.withdraw(self.agent_id, usd_to_micro(recall)) / SCALE
                if withdrawn > 0.0:
                    self.physical.operating_cash += withdrawn
                    self.physical.cum_margin_injected -= withdrawn
                    self.physical.repay_credit_if_excess(self.target_cash_floor * 0.60)
                    self.peak_equity_usd = max(1.0, self.peak_equity_usd - withdrawn)
        # 3) v4.3 P0 FIX: Silent working-capital replenishment from spare operating cash (prevents low-equity deadlock!)
        elif self.v43_realism and not self.physical.distressed and eq < work_floor:
            spare_cash = max(0.0, self.physical.operating_cash - self.target_cash_floor * 1.05)
            topup = min(spare_cash, work_floor - eq)
            if topup > 25_000.0:
                self.physical.operating_cash -= topup
                exchange.deposit(self.agent_id, usd_to_micro(topup))
                self.physical.cum_margin_injected += topup
        # 4) Sweep excess margin back to operating cash (always leaving >= working floor on exchange!)
        elif eq > max(target_eq * 1.65, work_floor * 1.50, self.effective_init_capital * 1.25):
            keep = max(target_eq * 1.35, work_floor * 1.15)
            excess = max(0.0, (eq - keep) * 0.40)
            withdrawn = exchange.withdraw(self.agent_id, usd_to_micro(excess)) / SCALE
            if withdrawn > 0.0:
                self.physical.operating_cash += withdrawn
                self.physical.cum_margin_injected -= withdrawn
                self.physical.repay_credit_if_excess(self.target_cash_floor)
                self.peak_equity_usd = max(1.0, self.peak_equity_usd - withdrawn)

    def evaluate_covenant_or_redemption(self, day_idx: int, exchange: Exchange) -> Optional[str]:
        if not self.v4_mode or not self.active or self.physical is None:
            return None
        p = self.physical
        acc = exchange.accounts[self.agent_id]
        if acc.is_bankrupt or p.is_insolvent or p.debt_principal <= 0.0:
            return None
        if day_idx - self._last_covenant_day < 15:
            return None

        eq = exchange.equity(self.agent_id) / SCALE
        im, _ = exchange.position_margins(self.agent_id)
        im_u = im / SCALE
        covenant_floor = max(450_000.0, self.target_cash_floor * 0.45)
        cred_util = p.credit_drawn / max(1.0, p.credit_limit)
        fut_dd = self.transfer_adjusted_drawdown() if self.v43_realism else ((eq - self.peak_equity_usd) / max(1.0, self.peak_equity_usd))

        # Level 2: Severe corporate cash exhaustion -> Dilutive Bridge Rescue (or bankruptcy on 2nd failure).
        # Note: unused warehouse_repo_available is an exchange VM-only facility and NEVER shields operating insolvency!
        if p.operating_cash < -400_000.0 and p.credit_available < 50_000.0:
            self._last_covenant_day = day_idx
            p.covenant_breaches += 1
            p.restructuring_count += 1
            if p.restructuring_count >= 2:
                p.is_insolvent = True
                p.distressed = True
                if not self.v43_realism:
                    acc.is_bankrupt = True
                return "INSOLVENCY"
            rescue = max(1_200_000.0, -p.operating_cash + 900_000.0)
            p.operating_cash += rescue
            p.bridge_financing_raised += rescue
            p.debt_spread_extra = min(0.11, p.debt_spread_extra + 0.025)
            p.monthly_gpu_contracts = max(p.init_monthly_gpu_contracts * 0.55, p.monthly_gpu_contracts * 0.82)
            p.equity_dilution_factor *= 0.75
            p.distressed = True
            return "BRIDGE_RESCUE"

        # Level 1: Covenant Breach ONLY when corporate liquidity is genuinely strained
        if (
            (p.liquid_available < covenant_floor)
            or (cred_util > 0.85)
            or (fut_dd < -0.55 and im_u > eq * 0.85 and p.margin_liquidity_available < im_u * 2.5)
        ):
            self._last_covenant_day = day_idx
            p.covenant_breaches += 1
            p.debt_spread_extra = min(0.10, p.debt_spread_extra + 0.014)
            p.credit_limit = max(p.credit_drawn, p.credit_limit * 0.88)
            p.distressed = True
            return "COVENANT_BREACH"
        return None

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        assert self.physical is not None
        if not self.active or exchange.accounts[self.agent_id].is_bankrupt or self.physical.is_insolvent:
            return
        if self.v4_mode:
            exchange.cancel_all_for_agent(self.agent_id)
        urg = self.directive.execution_urgency
        rm = self.directive.risk_mode
        style = self.directive.execution_style

        if self.participation_ramp_days > 0:
            ramp = self.participation_factor(snap.day_idx)
        elif self.v4_mode:
            ramp = 1.0
        else:
            ramp = min(1.0, (snap.day_idx + 1) / 15.0)

        spot_exposed_mo = self.physical.monthly_gpu_contracts * (1.0 - self.reserved_share)
        rm_mult = 1.0
        if self.v4_mode:
            if rm == "DEFENSIVE":
                rm_mult = 0.78
            elif rm == "OPPORTUNISTIC":
                rm_mult = 1.08

        total_short = int(round(spot_exposed_mo * self.hedge_horizon_months * self.directive.target_ratio * rm_mult * ramp))
        if self.physical.distressed:
            total_short = int(total_short * 0.40)

        acc = exchange.accounts[self.agent_id]
        if self.v4_mode:
            eq = exchange.equity(self.agent_id) / SCALE
            im, mm = exchange.position_margins(self.agent_id)
            im_u, mm_u = im / SCALE, mm / SCALE
            im_util = im_u / max(1.0, eq)
            has_vm_repo_backstop = (
                self.v43_realism
                and self._use_vm_repo()
                and self.warehouse_collateral_mode == "im_plus_vm_repo"
                and self.physical.warehouse_repo_available > max(250_000.0, im_u * 1.5)
                and eq > mm_u * 1.30
            )
            if im_util > max(0.86, 1.0 - self.directive.stop_loss_pct * 0.5) and not has_vm_repo_backstop:
                total_short = int(total_short * 0.65)
                urg = "URGENT"
                self._stop_loss_triggered_today = True

        active_slots = snap.active_slots or TENOR_SLOTS
        roll_dte_thresh = 9 if (self.v4_mode and style == "ICEBERG_STEALTH") else 5

        # Handle native spread rolling for every front-month suite (unified OR split G1/G2)
        suite_prefixes = ("G1_", "G2_") if any(s.startswith("G1_") for s in active_slots) else ("",)
        rolling_fronts: set[str] = set()
        for pref in suite_prefixes:
            m1_slot = f"{pref}M1"
            m2_slot = f"{pref}M2"
            pair_id = f"{m1_slot}-{m2_slot}"
            m1_sym = snap.slot_to_symbol.get(m1_slot)
            if m1_sym and m1_sym in snap.contracts and snap.contracts[m1_sym].dte <= roll_dte_thresh:
                rolling_fronts.add(m1_slot)
                if self.enable_native_spreads and pair_id in snap.spread_books:
                    cur_m1 = acc.qty(m1_sym)
                    if cur_m1 < -4:
                        roll_qty = min(abs(cur_m1), 40 if urg == "URGENT" else 22)
                        self._execute_spread_delta(exchange, snap, pair_id, roll_qty, urgency=urg, max_slice_qty=roll_qty)

        bucket_w = dict(self.directive.tenor_weights)
        if rolling_fronts:
            shift = bucket_w.get("M1", 0.0)
            bucket_w["M1"] = 0.0
            bucket_w["M2"] = bucket_w.get("M2", 0.0) + shift * 0.65
            bucket_w["Q1"] = bucket_w.get("Q1", 0.0) + shift * 0.35

        slot_dtes = {
            s: snap.contracts[snap.slot_to_symbol[s]].dte
            for s in active_slots
            if s in snap.slot_to_symbol and snap.slot_to_symbol[s] in snap.contracts
        }
        suite_w = None
        if len(suite_prefixes) == 2:
            g2_w = self.fleet_gen2_share(snap.day_idx)
            suite_w = {"G1_": 1.0 - g2_w, "G2_": g2_w}
        slot_weights = distribute_bucket_weights(bucket_w, active_slots, slot_dtes, suite_weights=suite_w)

        fresh_major = self.enable_microstructure_v4 and any(ev.severity >= 0.70 for ev in self.inbox_today) and snap.slice_idx < 2
        # Dominant cloud giant can lean long on M1 ahead of expiry if attempting a bull manipulation push
        giant_skew_bias = 0.0
        if self.enable_giant_manipulation and self.agent_id == "NC_GIANT_LOW" and self.directive.giant_action:
            g_sk = float(self.directive.giant_action.get("spot_quote_skew", 0.0))
            g_wh = float(self.directive.giant_action.get("capacity_withholding", 0.0))
            giant_skew_bias = g_sk + 0.8 * g_wh

        for slot in active_slots:
            sym = snap.slot_to_symbol.get(slot)
            if not sym or sym not in snap.contracts:
                continue
            cs = snap.contracts[sym]
            p_usd = cs.mark_price / SCALE
            ref_spot = snap.spot_index
            if slot.startswith("G1_") and snap.gen1_spot_index is not None:
                ref_spot = snap.gen1_spot_index
            elif slot.startswith("G2_") and snap.gen2_spot_norm_index is not None:
                ref_spot = snap.gen2_spot_norm_index
            exp_spot = ref_spot * (1.0 + 0.045 * self.signal_short + 0.065 * self.signal_far)
            rel_basis = (p_usd - exp_spot) / max(0.5, exp_spot)
            if self.v4_mode:
                elast_gain = 0.8 if rm == "DEFENSIVE" else 1.2
                elast = max(0.80, min(1.20, 1.0 + elast_gain * rel_basis))
            else:
                elast = max(0.35, min(1.45, 1.0 + 1.8 * rel_basis))
            target_q = -int(round(total_short * slot_weights.get(slot, 0.0) * elast))
            # If giant is explicitly attempting upward/downward expiry manipulation, overlay tactical front-month push!
            if abs(giant_skew_bias) > 0.04 and slot in ("M1", "G1_M1") and 1 <= cs.dte <= 10:
                tactical_push = int(round(giant_skew_bias * 4_500.0))
                target_q += tactical_push
            delta = target_q - acc.qty(sym)
            is_m1_roll = slot in rolling_fronts
            band = 4 if (is_m1_roll or urg == "URGENT" or rm == "DEFENSIVE" or fresh_major) else max(12 if len(active_slots) > 8 else 16, int(0.05 * abs(target_q)))
            if abs(delta) >= band:
                step_cap = 65 if (urg == "URGENT" or fresh_major) else 30
                frac = 0.42 if fresh_major else (0.32 if (urg == "URGENT" or is_m1_roll) else 0.18)
                slice_delta = int(round(delta * frac))
                if slice_delta == 0:
                    slice_delta = 5 if delta > 0 else -5
                self._execute_delta(exchange, snap, sym, slice_delta, urgency=urg, max_slice_qty=step_cap, execution_style=style)


class AILabAgent(BaseAgent):
    """AI Lab / Enterprise Inference Tenant hedging future compute cost by buying CX futures."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        persona: str,
        init_futures_cash: float,
        physical: PhysicalLedger,
        rng: np.random.Generator,
        hedge_horizon_months: float = 2.8,
        demand_elasticity: float = 0.25,
        revenue_multiplier: float = 1.0,
        base_hedge_ratio: float = 0.55,
        fixed_opex_per_day: float = 0.0,
        target_cash_floor: float = 1_500_000.0,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.AI_LAB,
            persona=persona,
            init_futures_cash=init_futures_cash,
            rng=rng,
            is_strategic=True,
            physical=physical,
        )
        self.hedge_horizon_months = hedge_horizon_months
        self.demand_elasticity = demand_elasticity
        self.revenue_multiplier = revenue_multiplier
        self.fixed_opex_per_day = fixed_opex_per_day
        self.target_cash_floor = target_cash_floor
        self.directive = StrategyDirective(
            target_ratio=base_hedge_ratio,
            tenor_weights={"M1": 0.15, "M2": 0.30, "Q1": 0.28, "Q2": 0.17, "Q3": 0.10},
        )
        self.current_crunch_spread: float = 1.0
        self._last_covenant_day = -30
        self._last_spot_ref: float = 3.50

    def on_eod_physical(
        self,
        day_idx: int,
        spot_true: float,
        power_price: float,
        fed_rate: float,
        credit_spread: float,
        api_price: float,
        utilization: float,
        gen1_spot_true: Optional[float] = None,
        gen2_spot_norm_true: Optional[float] = None,
        giant_withhold_frac: float = 0.0,
        surveillance_fine_usd: float = 0.0,
    ) -> float:
        assert self.physical is not None
        p = self.physical
        if p.is_insolvent:
            p.daily_physical_pnl.append(0.0)
            p.daily_rev_hist.append(0.0)
            p.daily_cost_hist.append(0.0)
            p.daily_int_hist.append(0.0)
            return 0.0

        # Realized compute spot cost reflects actual multi-generation fleet mix
        if self.gpu_model_regime != "single" and gen1_spot_true is not None and gen2_spot_norm_true is not None:
            g2_w = self.fleet_gen2_share(day_idx)
            eff_spot = (1.0 - g2_w) * gen1_spot_true + g2_w * gen2_spot_norm_true
        else:
            eff_spot = spot_true
        self._last_spot_ref = eff_spot

        # Endogenous AI Lab compute-budget adjustment (ONLY when DFB is active!)
        if self.v4_mode and self.enable_dfb_feedback and abs(self.directive.demand_adjustment) > 1e-4:
            growth = 1.0 + 0.0012 * self.directive.demand_adjustment
            lo_cap = p.init_monthly_gpu_contracts * 0.65
            hi_cap = p.init_monthly_gpu_contracts * 1.40
            p.monthly_gpu_contracts = float(max(lo_cap, min(hi_cap, p.monthly_gpu_contracts * growth)))

        eff_api = api_price * self.revenue_multiplier
        self.current_crunch_spread = eff_api - eff_spot
        self.crunch_spread_est = float(self.current_crunch_spread + self.rng.normal(0.0, 0.04))

        price_ratio = max(0.6, min(1.8, eff_spot / 3.2))
        elast_mult = max(0.55, min(1.25, price_ratio ** (-self.demand_elasticity)))
        daily_hours = (p.monthly_gpu_contracts * MULTIPLIER / 21.0) * elast_mult
        cost = daily_hours * eff_spot
        rev = daily_hours * eff_api
        # v4.3 realism: AI Labs carry real fixed R&D / research talent / data / non-compute opex + expensive venture debt!
        scale_ratio = p.monthly_gpu_contracts / max(1.0, p.init_monthly_gpu_contracts)
        opex_today = self.fixed_opex_per_day * (0.70 + 0.30 * scale_ratio)
        credit_rate = fed_rate + credit_spread + p.debt_spread_extra + (p.revolver_spread_extra if self.v43_realism else 0.015)
        overdraft_arrears = max(0.0, -p.operating_cash) if self.v43_realism else 0.0
        overdraft_int = (overdraft_arrears * (credit_rate + 0.04)) / 252.0
        interest = (p.credit_drawn * credit_rate + p.debt_principal * (fed_rate + credit_spread + p.debt_spread_extra)) / 252.0 + overdraft_int
        pnl = rev - cost - opex_today - interest

        p.operating_cash += pnl
        p.cum_spot_revenue += rev
        p.cum_spot_cost += cost
        p.cum_fixed_opex += opex_today
        p.cum_interest_paid += interest
        p.daily_physical_pnl.append(pnl)
        p.daily_rev_hist.append(rev)
        p.daily_cost_hist.append(cost + opex_today)
        p.daily_int_hist.append(interest)
        p.repay_credit_if_excess(self.target_cash_floor)

        if p.operating_cash < 0.0:
            draw = min(p.credit_available, -p.operating_cash)
            p.credit_drawn += draw
            p.operating_cash += draw
            if p.operating_cash < -300_000.0:
                p.distressed = True
        elif self.v4_mode and p.distressed and p.operating_cash > self.target_cash_floor * 1.15 and p.credit_drawn < p.credit_limit * 0.45:
            p.distressed = False
        return pnl

    def _working_margin_floor(self, target_eq: float) -> float:
        assert self.physical is not None
        if not self.v43_realism:
            return 0.0
        mandate_contracts = self.physical.monthly_gpu_contracts * self.hedge_horizon_months * max(0.20, self.directive.target_ratio)
        mandate_im = mandate_contracts * max(1.5, self._last_spot_ref) * MULTIPLIER * 0.15
        floor_cap = min(self.effective_init_capital * 0.65, max(mandate_im * 0.65, self.effective_init_capital * 0.25))
        return max(target_eq, floor_cap)

    def emergency_intraday_margin_transfer(self, exchange: Exchange) -> float:
        if not self.v4_mode or not self.active or self.physical is None:
            return 0.0
        acc = exchange.accounts[self.agent_id]
        if acc.is_bankrupt or self.physical.is_insolvent:
            return 0.0
        im, mm = exchange.position_margins(self.agent_id)
        if mm <= 0:
            return 0.0
        eq = exchange.equity(self.agent_id) / SCALE
        im_u, mm_u = im / SCALE, mm / SCALE
        if eq >= mm_u * 1.15:
            return 0.0
        target_eq = max(mm_u * 1.35, im_u * 1.05)
        need = max(0.0, target_eq - eq)
        cred_fee = 0.0030 if self.v43_realism else 0.0015
        cred_before = self.physical.credit_drawn
        got, _ = self.physical.pull_intraday_emergency_cash(need, cred_fee_rate=cred_fee)
        if got > 1.0:
            exchange.deposit(self.agent_id, usd_to_micro(got))
            self.physical.cum_margin_injected += got
            self.physical.margin_call_days += 1
            self._since_wakeup_mcs += 1
        if (self.physical.credit_drawn > cred_before + 1.0) or (got + 10_000.0 < need):
            self.physical.distressed_margin_call_days += 1
        if eq + got < mm_u:
            self.physical.distressed = True
        return got

    def handle_margin_transfer(self, exchange: Exchange) -> None:
        assert self.physical is not None
        acc = exchange.accounts[self.agent_id]
        if not self.active or acc.is_bankrupt or self.physical.is_insolvent:
            return
        eq = exchange.equity(self.agent_id) / SCALE
        im, mm = exchange.position_margins(self.agent_id)
        im_u, mm_u = im / SCALE, mm / SCALE
        buf_ratio = self.directive.margin_buffer_ratio
        if self.v4_mode and self.directive.risk_mode == "DEFENSIVE":
            buf_ratio = max(buf_ratio, 0.50)
        target_eq = im_u * (1.0 + buf_ratio)
        work_floor = self._working_margin_floor(target_eq)

        if (eq < 0.0) or (im_u > 0 and (eq < im_u * 1.05 or eq < mm_u * 1.35)):
            need = max(0.0, max(target_eq, 250_000.0 if eq < 0.0 else 0.0) - eq)
            cred_before = self.physical.credit_drawn
            got = self.physical.pull_cash(need)
            if got > 1.0:
                exchange.deposit(self.agent_id, usd_to_micro(got))
                self.physical.cum_margin_injected += got
            if eq < im_u or eq < 0.0:
                self.physical.margin_call_days += 1
                self._since_wakeup_mcs += 1
                if (self.physical.credit_drawn > cred_before + 1.0) or (got + 10_000.0 < need):
                    self.physical.distressed_margin_call_days += 1
            if got + 10_000.0 < (max(im_u, 0.0) - eq):
                self.physical.distressed = True
        elif (
            self.v43_realism
            and (self.physical.operating_cash < self.target_cash_floor * 0.60 or self.physical.credit_drawn > 1.0)
            and eq > max(target_eq * 1.15, mm_u * 1.50) + 25_000.0
        ):
            safe_keep = max(
                target_eq * 1.15,
                mm_u * 1.50,
                0.0 if self.physical.operating_cash < 0.0 else min(work_floor * 0.70, max(target_eq * 1.20, 200_000.0)),
            )
            cash_need = max(0.0, self.target_cash_floor * 0.75 - self.physical.operating_cash) + self.physical.credit_drawn
            recall = min(max(0.0, eq - safe_keep), cash_need)
            if recall > 10_000.0:
                withdrawn = exchange.withdraw(self.agent_id, usd_to_micro(recall)) / SCALE
                if withdrawn > 0.0:
                    self.physical.operating_cash += withdrawn
                    self.physical.cum_margin_injected -= withdrawn
                    self.physical.repay_credit_if_excess(self.target_cash_floor * 0.60)
                    self.peak_equity_usd = max(1.0, self.peak_equity_usd - withdrawn)
        elif self.v43_realism and not self.physical.distressed and eq < work_floor:
            spare_cash = max(0.0, self.physical.operating_cash - self.target_cash_floor * 1.05)
            topup = min(spare_cash, work_floor - eq)
            if topup > 25_000.0:
                self.physical.operating_cash -= topup
                exchange.deposit(self.agent_id, usd_to_micro(topup))
                self.physical.cum_margin_injected += topup
        elif eq > max(target_eq * 1.70, work_floor * 1.50, self.effective_init_capital * 1.30):
            keep = max(target_eq * 1.35, work_floor * 1.15)
            excess = max(0.0, (eq - keep) * 0.40)
            withdrawn = exchange.withdraw(self.agent_id, usd_to_micro(excess)) / SCALE
            if withdrawn > 0.0:
                self.physical.operating_cash += withdrawn
                self.physical.cum_margin_injected -= withdrawn
                self.physical.repay_credit_if_excess(self.target_cash_floor)
                self.peak_equity_usd = max(1.0, self.peak_equity_usd - withdrawn)

    def evaluate_covenant_or_redemption(self, day_idx: int, exchange: Exchange) -> Optional[str]:
        if not self.v4_mode or not self.active or self.physical is None:
            return None
        p = self.physical
        acc = exchange.accounts[self.agent_id]
        if acc.is_bankrupt or p.is_insolvent:
            return None
        if day_idx - self._last_covenant_day < 20:
            return None
        cred_util = p.credit_drawn / max(1.0, p.credit_limit)
        if p.operating_cash < -400_000.0 and p.credit_available < 100_000.0:
            self._last_covenant_day = day_idx
            p.covenant_breaches += 1
            p.restructuring_count += 1
            if p.restructuring_count >= 2:
                p.is_insolvent = True
                p.distressed = True
                if not self.v43_realism:
                    acc.is_bankrupt = True
                return "INSOLVENCY"
            rescue = max(1_500_000.0, -p.operating_cash + 1_000_000.0)
            p.operating_cash += rescue
            p.bridge_financing_raised += rescue
            p.debt_spread_extra = min(0.11, p.debt_spread_extra + 0.020)
            p.monthly_gpu_contracts = max(p.init_monthly_gpu_contracts * 0.55, p.monthly_gpu_contracts * 0.80)
            p.equity_dilution_factor *= 0.75
            p.distressed = True
            return "BRIDGE_RESCUE"
        if self.v43_realism and cred_util > 0.85 and p.operating_cash < self.target_cash_floor * 0.35:
            self._last_covenant_day = day_idx
            p.covenant_breaches += 1
            p.debt_spread_extra = min(0.10, p.debt_spread_extra + 0.012)
            p.credit_limit = max(p.credit_drawn, p.credit_limit * 0.90)
            p.distressed = True
            return "COVENANT_BREACH"
        return None

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        assert self.physical is not None
        if not self.active or exchange.accounts[self.agent_id].is_bankrupt or self.physical.is_insolvent:
            return
        if self.v4_mode:
            exchange.cancel_all_for_agent(self.agent_id)
        urg = self.directive.execution_urgency
        rm = self.directive.risk_mode
        style = self.directive.execution_style

        if self.participation_ramp_days > 0:
            ramp = self.participation_factor(snap.day_idx)
        elif self.v4_mode:
            ramp = 1.0
        else:
            ramp = min(1.0, (snap.day_idx + 1) / 15.0)

        rm_mult = 1.0
        if self.v4_mode:
            if rm == "DEFENSIVE":
                rm_mult = 0.78
            elif rm == "OPPORTUNISTIC":
                rm_mult = 1.08

        total_long = int(round(self.physical.monthly_gpu_contracts * self.hedge_horizon_months * self.directive.target_ratio * rm_mult * ramp))
        if self.physical.distressed:
            total_long = int(total_long * 0.35)

        acc = exchange.accounts[self.agent_id]
        if self.v4_mode:
            eq = exchange.equity(self.agent_id) / SCALE
            im, _ = exchange.position_margins(self.agent_id)
            im_util = (im / SCALE) / max(1.0, eq)
            if im_util > max(0.86, 1.0 - self.directive.stop_loss_pct * 0.5):
                total_long = int(total_long * 0.65)
                urg = "URGENT"
                self._stop_loss_triggered_today = True

        active_slots = snap.active_slots or TENOR_SLOTS
        roll_dte_thresh = 9 if (self.v4_mode and style == "ICEBERG_STEALTH") else 5

        suite_prefixes = ("G1_", "G2_") if any(s.startswith("G1_") for s in active_slots) else ("",)
        rolling_fronts: set[str] = set()
        for pref in suite_prefixes:
            m1_slot = f"{pref}M1"
            m2_slot = f"{pref}M2"
            pair_id = f"{m1_slot}-{m2_slot}"
            m1_sym = snap.slot_to_symbol.get(m1_slot)
            if m1_sym and m1_sym in snap.contracts and snap.contracts[m1_sym].dte <= roll_dte_thresh:
                rolling_fronts.add(m1_slot)
                if self.enable_native_spreads and pair_id in snap.spread_books:
                    cur_m1 = acc.qty(m1_sym)
                    if cur_m1 > 4:
                        roll_qty = min(cur_m1, 40 if urg == "URGENT" else 22)
                        self._execute_spread_delta(exchange, snap, pair_id, -roll_qty, urgency=urg, max_slice_qty=roll_qty)

        bucket_w = dict(self.directive.tenor_weights)
        if rolling_fronts:
            shift = bucket_w.get("M1", 0.0)
            bucket_w["M1"] = 0.0
            bucket_w["M2"] = bucket_w.get("M2", 0.0) + shift * 0.65
            bucket_w["Q1"] = bucket_w.get("Q1", 0.0) + shift * 0.35

        slot_dtes = {
            s: snap.contracts[snap.slot_to_symbol[s]].dte
            for s in active_slots
            if s in snap.slot_to_symbol and snap.slot_to_symbol[s] in snap.contracts
        }
        suite_w = None
        if len(suite_prefixes) == 2:
            g2_w = self.fleet_gen2_share(snap.day_idx)
            suite_w = {"G1_": 1.0 - g2_w, "G2_": g2_w}
        slot_weights = distribute_bucket_weights(bucket_w, active_slots, slot_dtes, suite_weights=suite_w)

        fresh_major = self.enable_microstructure_v4 and any(ev.severity >= 0.70 for ev in self.inbox_today) and snap.slice_idx < 2

        for slot in active_slots:
            sym = snap.slot_to_symbol.get(slot)
            if not sym or sym not in snap.contracts:
                continue
            cs = snap.contracts[sym]
            p_usd = cs.mark_price / SCALE
            ref_spot = snap.spot_index
            if slot.startswith("G1_") and snap.gen1_spot_index is not None:
                ref_spot = snap.gen1_spot_index
            elif slot.startswith("G2_") and snap.gen2_spot_norm_index is not None:
                ref_spot = snap.gen2_spot_norm_index
            exp_spot = ref_spot * (1.0 + 0.045 * self.signal_short + 0.065 * self.signal_far)
            rel_basis = (p_usd - exp_spot) / max(0.5, exp_spot)
            if self.v4_mode:
                elast_gain = 0.8 if rm == "DEFENSIVE" else 1.2
                elast = max(0.80, min(1.20, 1.0 - elast_gain * rel_basis))
            else:
                elast = max(0.25, min(1.45, 1.0 - 2.0 * rel_basis))
            target_q = int(round(total_long * slot_weights.get(slot, 0.0) * elast))
            delta = target_q - acc.qty(sym)
            is_m1_roll = slot in rolling_fronts
            band = 4 if (is_m1_roll or urg == "URGENT" or rm == "DEFENSIVE" or fresh_major) else max(12 if len(active_slots) > 8 else 16, int(0.05 * abs(target_q)))
            if abs(delta) >= band:
                step_cap = 60 if (urg == "URGENT" or fresh_major) else 28
                frac = 0.42 if fresh_major else (0.32 if (urg == "URGENT" or is_m1_roll) else 0.18)
                slice_delta = int(round(delta * frac))
                if slice_delta == 0:
                    slice_delta = 5 if delta > 0 else -5
                self._execute_delta(exchange, snap, sym, slice_delta, urgency=urg, max_slice_qty=step_cap, execution_style=style)
