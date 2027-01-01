"""Base agent abstractions, off-exchange physical ledger, episodic memory, and execution helpers (v3 + v4 + v4.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ..exchange import Exchange
from ..types import (
    AgentRole,
    MarketSnapshot,
    OrderType,
    PerceivedEvent,
    SCALE,
    SPREAD_PAIRS,
    SPREAD_PAIR_IDS,
    Side,
    StrategyContext,
    StrategyDirective,
    TENOR_SLOTS,
    TICK_SIZE,
    participation_ramp_factor,
    round_to_tick,
    usd_to_micro,
)


@dataclass
class PhysicalLedger:
    """Off-exchange operating cash, credit line, debt, warehouse-receipt repo, covenants, and physical PnL."""
    operating_cash: float = 0.0
    credit_limit: float = 0.0
    credit_drawn: float = 0.0
    debt_principal: float = 0.0
    debt_spread_extra: float = 0.0     # firm-specific spread over market credit_spread
    revolver_spread_extra: float = 0.02  # extra spread on drawn revolver over senior debt (higher in v4.3!)
    revolver_draw_fee: float = 0.0       # upfront draw fee on private credit line
    monthly_gpu_contracts: float = 0.0   # physical GPU-hrs/month divided by MULTIPLIER (1,000)
    init_monthly_gpu_contracts: float = 0.0
    cum_spot_revenue: float = 0.0
    cum_spot_cost: float = 0.0
    cum_power_cost: float = 0.0
    cum_interest_paid: float = 0.0
    cum_fixed_opex: float = 0.0
    cum_margin_injected: float = 0.0   # cash sent to exchange (minus withdrawals)
    daily_physical_pnl: List[float] = field(default_factory=list)
    margin_call_days: int = 0
    credit_exhausted_days: int = 0
    distressed: bool = False
    # v4 debt covenant & corporate metabolism state
    covenant_breaches: int = 0
    restructuring_count: int = 0
    emergency_transfers: int = 0
    cum_emergency_fees: float = 0.0
    bridge_financing_raised: float = 0.0
    equity_dilution_factor: float = 1.0
    is_insolvent: bool = False
    # v4.3 Warehouse Receipt VM Repo facility & rich corporate telemetry
    warehouse_repo_limit: float = 0.0
    warehouse_repo_drawn: float = 0.0
    cum_warehouse_repo_interest: float = 0.0
    cum_capex_cash_spent: float = 0.0
    cum_surveillance_fines: float = 0.0
    distressed_margin_call_days: int = 0
    repo_funded_mc_days: int = 0
    daily_rev_hist: List[float] = field(default_factory=list)
    daily_cost_hist: List[float] = field(default_factory=list)
    daily_int_hist: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.init_monthly_gpu_contracts <= 0.0:
            self.init_monthly_gpu_contracts = self.monthly_gpu_contracts

    @property
    def credit_available(self) -> float:
        return max(0.0, self.credit_limit - self.credit_drawn)

    @property
    def warehouse_repo_available(self) -> float:
        return max(0.0, self.warehouse_repo_limit - self.warehouse_repo_drawn)

    @property
    def liquid_available(self) -> float:
        """Unrestricted off-exchange corporate liquidity usable for operating expenses, debt service & covenants."""
        return max(0.0, self.operating_cash) + self.credit_available

    @property
    def margin_liquidity_available(self) -> float:
        """Total off-exchange liquidity usable for futures variation margin (includes clearinghouse VM repo)."""
        return self.liquid_available + self.warehouse_repo_available

    @property
    def net_operating_worth(self) -> float:
        """Net liquid off-exchange worth excluding fixed hardware asset."""
        return self.operating_cash - self.credit_drawn - self.warehouse_repo_drawn - self.debt_principal

    def pull_cash(
        self,
        amount_usd: float,
        allow_warehouse_repo: bool = False,
        cash_reserve_floor: float = 0.0,
    ) -> float:
        """Draw up to `amount_usd` for exchange margin or deficit cure.

        When `allow_warehouse_repo=True` and `cash_reserve_floor > 0`, treasury preserves
        core operating working capital (`cash_reserve_floor`) by tapping spare cash above floor first,
        then low-cost secured clearinghouse VM repo (`fed + 1.5%`), before dipping into core operating cash
        or expensive distressed revolver credit.
        """
        if amount_usd <= 0.0:
            return 0.0
        rem = amount_usd
        from_cash = 0.0
        from_repo = 0.0

        if allow_warehouse_repo and cash_reserve_floor > 0.0 and self.warehouse_repo_available > 0.0:
            spare_cash = max(0.0, self.operating_cash - cash_reserve_floor)
            take_spare = min(spare_cash, rem)
            self.operating_cash -= take_spare
            from_cash += take_spare
            rem -= take_spare

            if rem > 0.0 and self.warehouse_repo_available > 0.0:
                from_repo = min(self.warehouse_repo_available, rem)
                self.warehouse_repo_drawn += from_repo
                rem -= from_repo

        if rem > 0.0 and self.operating_cash > 0.0:
            take_core = min(max(0.0, self.operating_cash), rem)
            self.operating_cash -= take_core
            from_cash += take_core
            rem -= take_core

        if allow_warehouse_repo and rem > 0.0 and self.warehouse_repo_available > 0.0:
            extra_repo = min(self.warehouse_repo_available, rem)
            self.warehouse_repo_drawn += extra_repo
            from_repo += extra_repo
            rem -= extra_repo

        from_cred = min(self.credit_available, rem) if rem > 0.0 else 0.0
        self.credit_drawn += from_cred
        if from_cred > 0.0 and self.revolver_draw_fee > 0.0:
            fee = from_cred * self.revolver_draw_fee
            self.operating_cash -= fee
            self.cum_emergency_fees += fee

        got = from_cash + from_repo + from_cred
        if got + 1e-6 < amount_usd:
            self.credit_exhausted_days += 1
        return got

    def pull_intraday_emergency_cash(
        self,
        amount_usd: float,
        allow_warehouse_repo: bool = False,
        cred_fee_rate: float = 0.0015,
        cash_reserve_floor: float = 0.0,
    ) -> tuple[float, float]:
        """T+0 emergency margin wire: capped at 70% op_cash + 80% warehouse repo (if enabled) + 50% private revolver."""
        if amount_usd <= 0.0:
            return 0.0, 0.0
        cash_cap = max(0.0, self.operating_cash) * 0.70
        rem = amount_usd
        from_cash = 0.0
        from_repo = 0.0
        fee = 0.0
        repo_cap = (self.warehouse_repo_available * 0.80) if allow_warehouse_repo else 0.0

        if allow_warehouse_repo and cash_reserve_floor > 0.0 and repo_cap > 0.0:
            spare_cap = min(cash_cap, max(0.0, self.operating_cash - cash_reserve_floor))
            take_spare = min(spare_cap, rem)
            self.operating_cash -= take_spare
            from_cash += take_spare
            rem -= take_spare

            if rem > 0.0 and repo_cap > 0.0:
                from_repo = min(repo_cap, rem)
                self.warehouse_repo_drawn += from_repo
                rem -= from_repo
                fee += from_repo * 0.0005  # 5 bps clearinghouse repo settlement fee

        rem_cash_cap = max(0.0, cash_cap - from_cash)
        if rem > 0.0 and rem_cash_cap > 0.0:
            take_core = min(rem_cash_cap, rem)
            self.operating_cash -= take_core
            from_cash += take_core
            rem -= take_core

        rem_repo_cap = max(0.0, repo_cap - from_repo)
        if allow_warehouse_repo and rem > 0.0 and rem_repo_cap > 0.0:
            extra_repo = min(rem_repo_cap, rem)
            self.warehouse_repo_drawn += extra_repo
            from_repo += extra_repo
            rem -= extra_repo
            fee += extra_repo * 0.0005

        cred_cap = self.credit_available * 0.50
        from_cred = min(cred_cap, rem) if rem > 0.0 else 0.0
        self.credit_drawn += from_cred
        fee += from_cred * cred_fee_rate

        if fee > 0.0:
            self.operating_cash -= fee
            self.cum_emergency_fees += fee
        got = from_cash + from_repo + from_cred
        if got > 1.0:
            self.emergency_transfers += 1
        if got + 1e-6 < amount_usd:
            self.credit_exhausted_days += 1
        return got, fee

    def repay_credit_if_excess(self, target_cash_floor: float) -> None:
        """Repay expensive private revolver FIRST, then secured warehouse receipt repo."""
        if self.credit_drawn > 0.0 and self.operating_cash > target_cash_floor:
            repay = min(self.credit_drawn, self.operating_cash - target_cash_floor)
            self.operating_cash -= repay
            self.credit_drawn -= repay
        if self.warehouse_repo_drawn > 0.0 and self.operating_cash > target_cash_floor:
            repay_r = min(self.warehouse_repo_drawn, self.operating_cash - target_cash_floor)
            self.operating_cash -= repay_r
            self.warehouse_repo_drawn -= repay_r


class BaseAgent:
    """Common interface for all CORTEX Track 2 participants (v3 + v4 + v4.3)."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        role: AgentRole,
        persona: str,
        init_futures_cash: float,
        rng: np.random.Generator,
        is_strategic: bool = False,
        physical: Optional[PhysicalLedger] = None,
    ) -> None:
        self.agent_id = agent_id
        self.name = name
        self.role = role
        self.persona = persona
        self.init_futures_cash = init_futures_cash
        self.effective_init_capital: float = init_futures_cash
        self.rng = rng
        self.is_strategic = is_strategic
        self.physical = physical
        self.init_physical_net = physical.net_operating_worth if physical is not None else 0.0

        # Lifecycle & v4/v4.3 flags (configured by SimulationEngine)
        self.active: bool = True
        self.onboard_day: int = 0
        self.onboarding_cash_usd: float = init_futures_cash
        self.v4_mode: bool = False
        self.v43_realism: bool = False
        self.enable_dfb_feedback: bool = True
        self.enable_native_spreads: bool = False
        self.enable_microstructure_v4: bool = False
        self.gpu_model_regime: str = "single"
        self.warehouse_collateral_mode: str = "none"
        self.enable_giant_manipulation: bool = False
        self.participation_floor = 1.0
        self.participation_ramp_days = 0

        # Multi-generation fleet migration profile (used in v4.3 multi-gen accounting)
        self.gen2_share_init: float = 0.05
        self.gen2_share_end: float = 0.45

        # Strictly causal inbox & beliefs
        self.inbox_today: List[PerceivedEvent] = []
        self.inbox_since_wakeup: List[PerceivedEvent] = []
        self.news_memory: List[PerceivedEvent] = []
        self.signal_short: float = 0.0
        self.signal_far: float = 0.0
        self.signal_rate: float = 0.0
        self.signal_api: float = 0.0
        self.private_util_est: Optional[float] = None
        self.crunch_spread_est: Optional[float] = None

        # Cheap talk & public reputation
        self.public_credibility: float = 0.78
        self.last_cheap_talk_day: int = -99

        self.directive: StrategyDirective = StrategyDirective(
            target_ratio=0.5 if role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB) else 0.0,
            tenor_weights={"M1": 0.10, "M2": 0.30, "Q1": 0.30, "Q2": 0.20, "Q3": 0.10},
        )
        self.strategy_memory: List[Dict[str, Any]] = []
        self.episodic_lessons: List[Dict[str, Any]] = []
        self.wakeup_count: int = 0
        self.peak_equity_usd: float = init_futures_cash
        # v4.3 P0 fix: transfer-adjusted cumulative futures PnL & peak (immune to treasury profit sweeps!)
        self.cum_futures_pnl_usd: float = 0.0
        self.peak_adj_fut_equity_usd: float = init_futures_cash
        self.daily_total_pnl: List[float] = []
        self.daily_futures_pnl: List[float] = []

        # v4 wakeup-to-wakeup performance attribution state
        self._last_wakeup_day: int = -1
        self._last_wakeup_eq: float = init_futures_cash
        self._last_wakeup_net_dep: float = 0.0
        self._last_wakeup_op_cash: float = physical.operating_cash if physical is not None else 0.0
        self._last_wakeup_spot: float = 0.0
        self._last_wakeup_m1: float = 0.0
        self._last_wakeup_pos_net: int = 0
        self._since_wakeup_min_eq: float = init_futures_cash
        self._since_wakeup_liqs: int = 0
        self._since_wakeup_mcs: int = 0
        self._since_wakeup_stops: int = 0
        self._stop_loss_triggered_today: bool = False
        self._lp_redemption_count: int = 0
        self._redemption_cooldown_until: int = -1

    def fleet_gen2_share(self, day_idx: int) -> float:
        """Smooth firm-specific migration share of GEN2 GPUs over the 4-year horizon."""
        if day_idx < 300:
            return self.gen2_share_init
        frac = min(1.0, max(0.0, (day_idx - 300.0) / 720.0))
        return float(self.gen2_share_init + (self.gen2_share_end - self.gen2_share_init) * (frac ** 1.25))

    def participation_factor(self, day_idx: int) -> float:
        return participation_ramp_factor(day_idx, self.participation_floor, self.participation_ramp_days)

    def receive_events(self, events: List[PerceivedEvent]) -> None:
        self.inbox_today = events
        if events:
            self.inbox_since_wakeup.extend(events)
            self.news_memory.extend(events)
            if len(self.news_memory) > 60:
                self.news_memory = self.news_memory[-60:]

        self.signal_short *= 0.90
        self.signal_far *= 0.955
        self.signal_rate *= 0.94
        self.signal_api *= 0.94

        for ev in events:
            cred_w = 1.0 if self.role is AgentRole.RETAIL else max(0.15, min(1.0, ev.credibility))
            imp = ev.direction_hint * ev.severity * cred_w
            if ev.horizon_days <= 45:
                self.signal_short = float(max(-1.5, min(1.5, self.signal_short + 0.55 * imp)))
                self.signal_far = float(max(-1.5, min(1.5, self.signal_far + 0.25 * imp)))
            else:
                self.signal_short = float(max(-1.5, min(1.5, self.signal_short + 0.18 * imp)))
                self.signal_far = float(max(-1.5, min(1.5, self.signal_far + 0.55 * imp)))
            if ev.perceived_fed_bps != 0.0:
                self.signal_rate = float(max(-1.5, min(1.5, self.signal_rate + ev.perceived_fed_bps / 100.0)))
            if ev.perceived_api_delta != 0.0:
                self.signal_api = float(max(-1.5, min(1.5, self.signal_api + 2.0 * ev.perceived_api_delta)))

    def observe_daily_equity(self, eq_usd: float) -> None:
        if eq_usd < self._since_wakeup_min_eq:
            self._since_wakeup_min_eq = eq_usd

    def observe_daily_futures_pnl(self, fut_pnl_usd: float) -> None:
        """Update transfer-adjusted cumulative futures equity & high-water mark."""
        self.cum_futures_pnl_usd += fut_pnl_usd
        adj_eq = self.effective_init_capital + self.cum_futures_pnl_usd
        if adj_eq > self.peak_adj_fut_equity_usd:
            self.peak_adj_fut_equity_usd = adj_eq

    def transfer_adjusted_drawdown(self) -> float:
        """True trading drawdown immune to cash transfers between treasury and exchange wallet.
        For corporate hedgers (physical ledger present), normalize against effective futures capital
        plus unencumbered corporate cash (operating cash net of drawn revolver/repo) so a solvent
        hedge offset by physical operating gains does not clamp at a spurious -100% crisis DD,
        while debt-funded distress (credit_drawn >= operating_cash) keeps full drawdown sensitivity.
        """
        if self.physical is not None:
            unencumbered_cash = max(
                0.0,
                self.physical.operating_cash - self.physical.credit_drawn - self.physical.warehouse_repo_drawn,
            )
            corp_base = self.effective_init_capital + unencumbered_cash
            base = max(1.0, self.effective_init_capital, self.peak_adj_fut_equity_usd, corp_base)
        else:
            base = max(1.0, self.effective_init_capital, self.peak_adj_fut_equity_usd)
        adj_eq = self.effective_init_capital + self.cum_futures_pnl_usd
        return max(-1.0, min(0.0, (adj_eq - self.peak_adj_fut_equity_usd) / base))

    def compute_pnl_attribution(self, exchange: Exchange, snap: MarketSnapshot) -> Dict[str, Any]:
        acc = exchange.accounts[self.agent_id]
        eq = exchange.equity(self.agent_id) / SCALE
        net_dep = acc.net_deposits / SCALE
        m1_sym = snap.slot_to_symbol.get(snap.active_slots[0]) if snap.active_slots else snap.slot_to_symbol.get("M1")
        m1_p = (snap.contracts[m1_sym].mark_price / SCALE) if (m1_sym and m1_sym in snap.contracts) else snap.spot_index
        if self._last_wakeup_day < 0:
            return {
                "days_elapsed": snap.day_idx,
                "fut_pnl_since_usd": round(self.cum_futures_pnl_usd, 0),
                "ret_since_pct": 0.0,
                "trough_dd_since_pct": 0.0,
                "liqs_since": self._since_wakeup_liqs,
                "margin_calls_since": self._since_wakeup_mcs,
                "stops_since": self._since_wakeup_stops,
            }
        fut_pnl = (eq - self._last_wakeup_eq) - (net_dep - self._last_wakeup_net_dep)
        # For hedgers, denominator uses effective capital (so swept wallets don't distort % returns!)
        denom = max(50_000.0, self.effective_init_capital if (self.v43_realism and self.physical is not None) else self._last_wakeup_eq)
        ret_pct = (fut_pnl / denom) * 100.0
        trough_dd = ((self._since_wakeup_min_eq - self._last_wakeup_eq) / denom) * 100.0
        spot_chg = ((snap.spot_index / self._last_wakeup_spot) - 1.0) * 100.0 if self._last_wakeup_spot > 0 else 0.0
        m1_chg = ((m1_p / self._last_wakeup_m1) - 1.0) * 100.0 if self._last_wakeup_m1 > 0 else 0.0
        out: Dict[str, Any] = {
            "days_elapsed": snap.day_idx - self._last_wakeup_day,
            "fut_pnl_since_usd": round(fut_pnl, 0),
            "ret_since_pct": round(ret_pct, 2),
            "trough_dd_since_pct": round(min(0.0, trough_dd), 2),
            "prev_net_pos": self._last_wakeup_pos_net,
            "spot_chg_since_pct": round(spot_chg, 2),
            "m1_chg_since_pct": round(m1_chg, 2),
            "liqs_since": self._since_wakeup_liqs,
            "margin_calls_since": self._since_wakeup_mcs,
            "stops_since": self._since_wakeup_stops,
        }
        if self.physical is not None:
            out["op_cash_chg_usd"] = round(self.physical.operating_cash - self._last_wakeup_op_cash, 0)
            out["cum_fut_pnl_usd"] = round(self.cum_futures_pnl_usd, 0)
        return out

    def record_wakeup_completed(
        self,
        day_idx: int,
        date_str: str,
        reason: str,
        directive: StrategyDirective,
        exchange: Exchange,
        snap: MarketSnapshot,
        attribution: Dict[str, Any],
    ) -> None:
        acc = exchange.accounts[self.agent_id]
        eq = exchange.equity(self.agent_id) / SCALE
        net_dep = acc.net_deposits / SCALE
        m1_sym = snap.slot_to_symbol.get(snap.active_slots[0]) if snap.active_slots else snap.slot_to_symbol.get("M1")
        m1_p = (snap.contracts[m1_sym].mark_price / SCALE) if (m1_sym and m1_sym in snap.contracts) else snap.spot_index
        net_pos = sum(p.qty for p in acc.positions.values())

        if self.strategy_memory and self._last_wakeup_day >= 0:
            self.strategy_memory[-1]["outcome_pnl_usd"] = attribution.get("fut_pnl_since_usd", 0.0)
            self.strategy_memory[-1]["outcome_ret_pct"] = attribution.get("ret_since_pct", 0.0)
            self.strategy_memory[-1]["outcome_liqs"] = attribution.get("liqs_since", 0)

        self.strategy_memory.append({
            "date": date_str,
            "day_idx": day_idx,
            "trigger": reason,
            "target_ratio": round(directive.target_ratio, 3),
            "risk_mode": directive.risk_mode,
            "execution_style": directive.execution_style,
            "predator_mode": directive.predator_mode,
            "rationale": directive.rationale[:280],
        })
        max_mem = 18 if self.v43_realism else (12 if self.v4_mode else 6)
        if len(self.strategy_memory) > max_mem:
            self.strategy_memory = self.strategy_memory[-max_mem:]

        ret_p = float(attribution.get("ret_since_pct", 0.0))
        trough_p = float(attribution.get("trough_dd_since_pct", 0.0))
        liqs_s = int(attribution.get("liqs_since", 0))
        stops_s = int(attribution.get("stops_since", 0))
        lesson_txt = (directive.memory_lesson or "").strip()
        if not lesson_txt and self.v4_mode and (liqs_s > 0 or stops_s > 0 or trough_p <= -12.0 or abs(ret_p) >= 14.0):
            tag = "LIQUIDATION_SCAR" if liqs_s > 0 else ("STOP_OUT" if stops_s > 0 else ("DRAWDOWN_SHOCK" if ret_p < 0 else "BIG_WIN"))
            lesson_txt = (
                f"[{tag}] prev_pos={attribution.get('prev_net_pos', 0)} m1_chg={attribution.get('m1_chg_since_pct', 0):+.1f}% "
                f"pnl=${attribution.get('fut_pnl_since_usd', 0):+.0f} ({ret_p:+.1f}%, trough {trough_p:.1f}%, liqs={liqs_s})."
            )
        if lesson_txt:
            self.episodic_lessons.append({
                "day_idx": day_idx,
                "date": date_str,
                "trigger": reason,
                "pnl_usd": attribution.get("fut_pnl_since_usd", 0.0),
                "ret_pct": round(ret_p, 1),
                "lesson": lesson_txt[:340],
            })
            if len(self.episodic_lessons) > 24:
                self.episodic_lessons = self.episodic_lessons[:4] + self.episodic_lessons[-20:]

        self._last_wakeup_day = day_idx
        self._last_wakeup_eq = max(1.0, eq)
        self._last_wakeup_net_dep = net_dep
        self._last_wakeup_op_cash = self.physical.operating_cash if self.physical is not None else 0.0
        self._last_wakeup_spot = snap.spot_index
        self._last_wakeup_m1 = m1_p
        self._last_wakeup_pos_net = net_pos
        self._since_wakeup_min_eq = eq
        self._since_wakeup_liqs = 0
        self._since_wakeup_mcs = 0
        self._since_wakeup_stops = 0

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        raise NotImplementedError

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
        return 0.0

    def emergency_intraday_margin_transfer(self, exchange: Exchange) -> float:
        return 0.0

    def handle_margin_transfer(self, exchange: Exchange) -> None:
        return None

    def evaluate_covenant_or_redemption(self, day_idx: int, exchange: Exchange) -> Optional[str]:
        return None

    def _build_strategy_context(
        self,
        exchange: Exchange,
        snap: MarketSnapshot,
        reason,
        market_trajectory: Optional[List[Dict[str, Any]]] = None,
        cot_history: Optional[List[Dict[str, Any]]] = None,
        institutional_rules: Optional[Dict[str, Any]] = None,
        recent_liq_tape: Optional[List[Dict[str, Any]]] = None,
    ) -> StrategyContext:
        eq = exchange.equity(self.agent_id) / SCALE
        wal = exchange.accounts[self.agent_id].wallet_balance / SCALE
        im, mm = exchange.position_margins(self.agent_id)
        im_u, mm_u = im / SCALE, mm / SCALE
        self.peak_equity_usd = max(self.peak_equity_usd, eq)

        # v4.3 P0 FIX: Hedgers use transfer-adjusted futures drawdown so sweeping profit to op_cash NEVER creates -99.9% fake DD!
        if self.v43_realism and self.physical is not None:
            dd = self.transfer_adjusted_drawdown()
        else:
            dd = (eq - self.peak_equity_usd) / max(1.0, self.peak_equity_usd)

        active_slots = snap.active_slots or TENOR_SLOTS
        pos_slot = {
            slot: exchange.accounts[self.agent_id].qty(snap.slot_to_symbol[slot])
            for slot in active_slots
            if slot in snap.slot_to_symbol
        }
        curve = []
        for slot in active_slots:
            sym = snap.slot_to_symbol.get(slot)
            if sym and sym in snap.contracts:
                cs = snap.contracts[sym]
                ref_s = snap.spot_index
                if slot.startswith("G1_") and snap.gen1_spot_index is not None:
                    ref_s = snap.gen1_spot_index
                elif slot.startswith("G2_") and snap.gen2_spot_norm_index is not None:
                    ref_s = snap.gen2_spot_norm_index
                curve.append({
                    "slot": slot,
                    "symbol": sym,
                    "dte": cs.dte,
                    "mark_usd": round(cs.mark_price / SCALE, 3),
                    "spread_usd": round(cs.spread_usd, 3),
                    "basis_vs_spot": round(cs.mark_price / SCALE - ref_s, 3),
                    "oi": cs.open_interest,
                    "vol": cs.daily_volume,
                })

        spread_curve = []
        if snap.spread_books:
            for pid, sb in snap.spread_books.items():
                eb = sb.effective_bid
                ea = sb.effective_ask
                spread_curve.append({
                    "pair": pid,
                    "mark": round(sb.mark_spread / SCALE, 3),
                    "bid": round(eb / SCALE, 3) if eb is not None else None,
                    "ask": round(ea / SCALE, 3) if ea is not None else None,
                    "vol": sb.daily_volume,
                })

        sh = snap.spot_history
        s_now = snap.spot_index
        r5 = (s_now / sh[-6] - 1.0) if len(sh) >= 6 else 0.0
        r20 = (s_now / sh[-21] - 1.0) if len(sh) >= 21 else 0.0
        r60 = (s_now / sh[-61] - 1.0) if len(sh) >= 61 else 0.0

        m1_slot = active_slots[0]
        m1_sym = snap.slot_to_symbol.get(m1_slot)
        m1_mark_usd = (snap.contracts[m1_sym].mark_price / SCALE) if (m1_sym and m1_sym in snap.contracts) else s_now
        net_q = sum(pos_slot.values())
        est_1pct_pnl = 0.0
        for slot, q in pos_slot.items():
            sym = snap.slot_to_symbol.get(slot)
            if q != 0 and sym and sym in snap.contracts:
                est_1pct_pnl += q * (snap.contracts[sym].mark_price / SCALE) * 1_000.0 * 0.01

        phys: Dict[str, float] = {}
        cov_status: Dict[str, Any] = {}
        corp_fin: Dict[str, Any] = {}
        if self.physical is not None:
            p = self.physical
            phys = {
                "operating_cash_usd": round(p.operating_cash, 1),
                "credit_available_usd": round(p.credit_available, 1),
                "credit_drawn_usd": round(p.credit_drawn, 1),
                "debt_principal_usd": round(p.debt_principal, 1),
                "monthly_gpu_contracts": round(p.monthly_gpu_contracts, 1),
                "margin_call_days": p.margin_call_days,
                "distressed": float(p.distressed),
            }
            if self.v4_mode:
                cov_status = {
                    "covenant_breaches": p.covenant_breaches,
                    "restructurings": p.restructuring_count,
                    "debt_spread_bps": round(p.debt_spread_extra * 10_000.0, 0),
                    "emergency_wires": p.emergency_transfers,
                    "scale_vs_init": round(p.monthly_gpu_contracts / max(1.0, p.init_monthly_gpu_contracts), 3),
                    "credibility": round(self.public_credibility, 2),
                }
            if self.v43_realism:
                rev_21 = sum(p.daily_rev_hist[-21:]) if p.daily_rev_hist else 0.0
                cost_21 = sum(p.daily_cost_hist[-21:]) if p.daily_cost_hist else 0.0
                int_21 = sum(p.daily_int_hist[-21:]) if p.daily_int_hist else 0.0
                pnl_21 = sum(p.daily_physical_pnl[-21:]) if p.daily_physical_pnl else 0.0
                daily_burn = max(0.0, -pnl_21 / max(1, min(21, len(p.daily_physical_pnl))))
                runway_days = int(p.liquid_available / daily_burn) if daily_burn > 1_000.0 else 999
                eff_debt_apr = snap.fed_rate_public + snap.credit_spread_public + p.debt_spread_extra
                eff_rev_apr = eff_debt_apr + p.revolver_spread_extra
                corp_fin = {
                    "rev_21d_usd": round(rev_21, 0),
                    "opex_cost_21d_usd": round(cost_21, 0),
                    "interest_21d_usd": round(int_21, 0),
                    "phys_pnl_21d_usd": round(pnl_21, 0),
                    "cum_phys_pnl_usd": round(sum(p.daily_physical_pnl), 0),
                    "cum_fut_pnl_usd": round(self.cum_futures_pnl_usd, 0),
                    "senior_debt_apr_pct": round(eff_debt_apr * 100.0, 2),
                    "revolver_apr_pct": round(eff_rev_apr * 100.0, 2),
                    "cash_runway_days": min(999, runway_days),
                    "fleet_gen2_share": round(self.fleet_gen2_share(snap.day_idx), 3),
                }
                if self.warehouse_collateral_mode != "none" and self.role is AgentRole.NEOCLOUD:
                    corp_fin["wh_pledged_contracts"] = int(exchange.pledged_short_contracts.get(self.agent_id, 0))
                    corp_fin["wh_repo_avail_usd"] = round(p.warehouse_repo_available, 0)
                    corp_fin["wh_repo_drawn_usd"] = round(p.warehouse_repo_drawn, 0)
                    corp_fin["wh_repo_apr_pct"] = round((snap.fed_rate_public + 0.015) * 100.0, 2)
                if p.cum_surveillance_fines > 0:
                    corp_fin["surveillance_fines_usd"] = round(p.cum_surveillance_fines, 0)

        exp_spec: Dict[str, Any] = {
            "prev_target_ratio": round(self.directive.target_ratio, 3),
            "prev_risk_mode": self.directive.risk_mode,
        }
        if self.v4_mode:
            exp_spec["prev_exec_style"] = self.directive.execution_style
            exp_spec["prev_stop_loss_pct"] = round(self.directive.stop_loss_pct, 3)
            exp_spec["public_credibility"] = round(self.public_credibility, 2)

        if self.role is AgentRole.NEOCLOUD and self.physical is not None:
            res_sh = float(getattr(self, "reserved_share", 0.0))
            hor_m = float(getattr(self, "hedge_horizon_months", 3.0))
            spot_exp_mo = self.physical.monthly_gpu_contracts * (1.0 - res_sh)
            fwd_exp = spot_exp_mo * hor_m
            exp_spec.update({
                "reserved_share": round(res_sh, 3),
                "hedge_horizon_mo": round(hor_m, 2),
                "spot_exposed_mo": round(spot_exp_mo, 1),
                "exposed_fwd_contracts": round(fwd_exp, 1),
                "cur_eff_ratio": round((-net_q) / max(1.0, fwd_exp), 3),
                "prev_capex_adj": round(self.directive.capex_adjustment, 2),
            })
            if self.enable_giant_manipulation and self.agent_id == "NC_GIANT_LOW":
                exp_spec["dominant_spot_share"] = 0.35
                exp_spec["prev_giant_action"] = self.directive.giant_action or {"spot_quote_skew": 0.0, "capacity_withholding": 0.0}
        elif self.role is AgentRole.AI_LAB and self.physical is not None:
            hor_m = float(getattr(self, "hedge_horizon_months", 2.8))
            fwd_exp = self.physical.monthly_gpu_contracts * hor_m
            exp_spec.update({
                "hedge_horizon_mo": round(hor_m, 2),
                "exposed_fwd_contracts": round(fwd_exp, 1),
                "cur_eff_ratio": round(net_q / max(1.0, fwd_exp), 3),
                "demand_elasticity": round(float(getattr(self, "demand_elasticity", 0.25)), 2),
                "rev_multiplier": round(float(getattr(self, "revenue_multiplier", 1.0)), 2),
                "prev_demand_adj": round(self.directive.demand_adjustment, 2),
            })
        elif self.role is AgentRole.MACRO_FUND:
            mlev = float(getattr(self, "max_leverage", 2.2))
            exp_spec.update({
                "style": str(getattr(self, "style", "FUNDAMENTAL")),
                "max_leverage": round(mlev, 2),
                "max_notional_usd": round(max(0.0, eq) * mlev, 0),
                "prev_slope_bet": round(self.directive.curve_slope_bet, 3),
                "prev_spread_targets": dict(self.directive.spread_targets),
            })
        elif self.role is AgentRole.CTA:
            exp_spec.update({
                "fast_win": int(getattr(self, "fast_win", 10)),
                "slow_win": int(getattr(self, "slow_win", 32)),
                "max_leverage": round(float(getattr(self, "max_leverage", 2.2)), 2),
                "fast_ma_usd": round(float(getattr(self, "last_fast_ma", m1_mark_usd)), 3),
                "slow_ma_usd": round(float(getattr(self, "last_slow_ma", m1_mark_usd)), 3),
                "quant_trend_sig": round(float(getattr(self, "last_trend_sig", 0.0)), 3),
            })
        elif self.role is AgentRole.PREDATOR:
            exp_spec.update({
                "max_leverage": round(float(getattr(self, "max_leverage", 2.6)), 2),
                "max_oi_share": round(float(getattr(self, "max_oi_share", 0.18)), 2),
                "prev_predator_mode": self.directive.predator_mode,
                "prev_spread_targets": dict(self.directive.spread_targets),
            })

        inbox_limit = 24 if self.v43_realism else (16 if self.v4_mode else 10)
        det_cap = 320 if self.v43_realism else 180
        inbox_items = []
        for ev in self.inbox_since_wakeup[-inbox_limit:]:
            deltas: Dict[str, float] = {}
            if abs(ev.perceived_fed_bps) > 1e-3:
                deltas["fed_bps"] = round(ev.perceived_fed_bps, 1)
            if abs(ev.perceived_copper_delta) > 1e-3:
                deltas["copper"] = round(ev.perceived_copper_delta, 3)
            if abs(ev.perceived_power_delta) > 1e-2:
                deltas["power_mwh"] = round(ev.perceived_power_delta, 1)
            if abs(ev.perceived_gpu_delay_days) > 0.1:
                deltas["gpu_delay_d"] = round(ev.perceived_gpu_delay_days, 1)
            if abs(ev.perceived_demand_delta) > 1e-3:
                deltas["demand"] = round(ev.perceived_demand_delta, 3)
            if abs(ev.perceived_efficiency_delta) > 1e-3:
                deltas["eff"] = round(ev.perceived_efficiency_delta, 3)
            if abs(ev.perceived_api_delta) > 1e-3:
                deltas["api"] = round(ev.perceived_api_delta, 3)
            item: Dict[str, Any] = {
                "date": ev.date_str,
                "day_idx": ev.day_received,
                "category": ev.category.value,
                "headline": ev.headline,
                "detail": ev.detail[:det_cap],
                "headline_anon": ev.headline_anon or ev.headline,
                "detail_anon": (ev.detail_anon or ev.detail)[:det_cap],
                "severity": round(ev.severity, 2),
                "direction_hint": round(ev.direction_hint, 2),
                "horizon_days": ev.horizon_days,
                "early_signal": ev.is_early_signal,
                "source_tier": ev.source_tier,
                "credibility": round(ev.credibility, 2),
                "hop": ev.hop_count,
            }
            if ev.stated_by:
                item["stated_by"] = ev.stated_by
            if deltas:
                item["deltas"] = deltas
            inbox_items.append(item)

        mem_slice = self.strategy_memory[-16:] if self.v43_realism else (self.strategy_memory[-10:] if self.v4_mode else self.strategy_memory[-3:])
        attrib = self.compute_pnl_attribution(exchange, snap) if self.v4_mode else {}

        mg_state: Dict[str, Any] = {}
        if self.gpu_model_regime != "single" and snap.gen1_spot_index is not None and snap.gen2_spot_norm_index is not None:
            mg_state = {
                "regime": self.gpu_model_regime,
                "gen1_spot_idx": round(snap.gen1_spot_index, 3),
                "gen2_norm_idx": round(snap.gen2_spot_norm_index, 3),
                "gen2_perf_ratio": round(snap.gen2_perf_ratio, 3),
                "gen2_mkt_share": round(snap.gen2_market_share, 3),
            }

        return StrategyContext(
            agent_id=self.agent_id,
            agent_name=self.name,
            role=self.role,
            persona=self.persona,
            day_idx=snap.day_idx,
            date_str=snap.date_str,
            trigger_reason=reason,
            portfolio={
                "equity_usd": round(eq, 1),
                "wallet_usd": round(wal, 1),
                "im_usd": round(im_u, 1),
                "mm_usd": round(mm_u, 1),
                "im_buffer_usd": round(eq - im_u, 1),
                "mm_buffer_usd": round(eq - mm_u, 1),
                "margin_util": round(im_u / max(1.0, eq), 3),
                "mm_buffer": round((eq - mm_u) / max(1.0, eq), 3),
                "drawdown": round(dd, 3),
                "net_contracts": net_q,
                "gross_contracts": sum(abs(v) for v in pos_slot.values()),
                "est_1pct_move_pnl_usd": round(est_1pct_pnl, 1),
                "im_per_contract_usd": round(m1_mark_usd * 150.0, 1),
            },
            positions_by_slot=pos_slot,
            physical_state=phys,
            curve=curve,
            spot_index=round(s_now, 3),
            spot_ret_5d=round(r5, 4),
            spot_ret_20d=round(r20, 4),
            spot_ret_60d=round(r60, 4),
            realized_vol_20d=round(snap.realized_vol_20d, 4),
            fed_rate_public=round(snap.fed_rate_public, 4),
            retail_sentiment=round(snap.retail_sentiment, 3),
            market_participation=round(self.participation_factor(snap.day_idx), 4),
            market_participation_floor=round(self.participation_floor, 4),
            market_participation_ramp_days=self.participation_ramp_days,
            private_utilization_est=round(self.private_util_est, 3) if self.private_util_est is not None else None,
            crunch_spread_usd=round(self.crunch_spread_est, 3) if self.crunch_spread_est is not None else None,
            news_inbox=inbox_items,
            recent_memory=mem_slice,
            exposure_spec=exp_spec,
            spread_curve=spread_curve,
            cot_summary=snap.cot_report.to_compact_dict() if snap.cot_report is not None else None,
            pnl_attribution=attrib,
            episodic_lessons=list(self.episodic_lessons) if self.v4_mode else [],
            covenant_status=cov_status,
            market_regime_stats={
                "liq_5d": snap.recent_liquidations_5d,
                "liq_qty_5d": snap.recent_liq_contracts_5d,
                "kol_sent": round(snap.kol_sentiment, 3),
                "credit_spread": round(snap.credit_spread_public, 4),
            } if self.v4_mode else {},
            public_statements=list(snap.public_statements[-6:]) if self.v4_mode else [],
            prompt_profile="v4.3" if self.v43_realism else ("v4" if self.v4_mode else "v3"),
            market_trajectory=list(market_trajectory or []),
            cot_history=list(cot_history or []),
            institutional_rules=dict(institutional_rules or {}),
            corporate_financials=corp_fin,
            multigen_state=mg_state,
            recent_liq_tape=list(recent_liq_tape or []),
        )

    def _execute_delta(
        self,
        exchange: Exchange,
        snap: MarketSnapshot,
        symbol: str,
        delta: int,
        urgency: str = "NORMAL",
        max_slice_qty: int = 80,
        execution_style: Optional[str] = None,
    ) -> None:
        if delta == 0 or symbol not in snap.contracts:
            return
        if self.v4_mode and hasattr(exchange, "cancel_for_agent_symbol"):
            exchange.cancel_for_agent_symbol(self.agent_id, symbol)

        cs = snap.contracts[symbol]
        side = Side.BUY if delta > 0 else Side.SELL
        style = (execution_style or self.directive.execution_style or "TWAP_NORMAL").upper()
        cur_q = exchange.accounts[self.agent_id].qty(symbol)
        is_reducing = (delta > 0 and cur_q < 0) or (delta < 0 and cur_q > 0)

        if self.v4_mode and style == "ICEBERG_STEALTH" and urgency != "URGENT":
            cap = max(4, int(round(max_slice_qty * float(self.rng.uniform(0.45, 0.75)))))
            qty = min(abs(delta), cap)
        else:
            qty = min(abs(delta), max_slice_qty)
        if qty <= 0:
            return

        mark = cs.mark_price
        bb, ba = cs.best_bid, cs.best_ask

        if urgency == "URGENT" or (self.v4_mode and style == "AGGRESSIVE_IOC"):
            slip = int(mark * (0.015 if urgency == "URGENT" else 0.008))
            p = round_to_tick(mark + slip, TICK_SIZE) if side is Side.BUY else round_to_tick(mark - slip, TICK_SIZE)
            p = max(cs.limit_down, min(cs.limit_up, p))
            exchange.submit_order(self.agent_id, symbol, side, qty, OrderType.IOC, price=p)
            return

        if urgency == "PATIENT" or (self.v4_mode and style == "PASSIVE_LADDER"):
            if self.v4_mode and style == "PASSIVE_LADDER" and qty >= 6:
                q1 = qty // 2
                q2 = qty - q1
                if side is Side.BUY:
                    p1 = bb if bb is not None else round_to_tick(mark - TICK_SIZE, TICK_SIZE)
                    p2 = max(cs.limit_down, p1 - TICK_SIZE * 2)
                else:
                    p1 = ba if ba is not None else round_to_tick(mark + TICK_SIZE, TICK_SIZE)
                    p2 = min(cs.limit_up, p1 + TICK_SIZE * 2)
                exchange.submit_order(self.agent_id, symbol, side, q1, OrderType.POST_ONLY, price=max(cs.limit_down, min(cs.limit_up, p1)))
                exchange.submit_order(self.agent_id, symbol, side, q2, OrderType.POST_ONLY, price=max(cs.limit_down, min(cs.limit_up, p2)))
                return
            if side is Side.BUY:
                p = bb if bb is not None else round_to_tick(mark - TICK_SIZE, TICK_SIZE)
            else:
                p = ba if ba is not None else round_to_tick(mark + TICK_SIZE, TICK_SIZE)
            p = max(cs.limit_down, min(cs.limit_up, p))
            exchange.submit_order(self.agent_id, symbol, side, qty, OrderType.POST_ONLY, price=p)
            return

        cross_tol = 0.022 if (self.v4_mode and is_reducing) else 0.012
        if side is Side.BUY:
            if ba is not None and ba <= mark + int(mark * cross_tol):
                exchange.submit_order(self.agent_id, symbol, side, qty, OrderType.IOC, price=ba)
            else:
                p = round_to_tick(min(mark + TICK_SIZE, (ba - TICK_SIZE) if ba else mark), TICK_SIZE)
                exchange.submit_order(self.agent_id, symbol, side, qty, OrderType.LIMIT, price=max(cs.limit_down, min(cs.limit_up, p)))
        else:
            if bb is not None and bb >= mark - int(mark * cross_tol):
                exchange.submit_order(self.agent_id, symbol, side, qty, OrderType.IOC, price=bb)
            else:
                p = round_to_tick(max(mark - TICK_SIZE, (bb + TICK_SIZE) if bb else mark), TICK_SIZE)
                exchange.submit_order(self.agent_id, symbol, side, qty, OrderType.LIMIT, price=max(cs.limit_down, min(cs.limit_up, p)))

    def _execute_spread_delta(
        self,
        exchange: Exchange,
        snap: MarketSnapshot,
        pair_id: str,
        delta: int,
        urgency: str = "NORMAL",
        max_slice_qty: int = 40,
    ) -> int:
        if delta == 0 or pair_id not in snap.spread_books or not hasattr(exchange, "submit_spread_order"):
            return 0
        if self.v4_mode and hasattr(exchange, "cancel_spread_for_agent_pair"):
            exchange.cancel_spread_for_agent_pair(self.agent_id, pair_id)
        sb = snap.spread_books[pair_id]
        side = Side.BUY if delta > 0 else Side.SELL
        qty = min(abs(delta), max_slice_qty)
        if qty <= 0:
            return 0
        eb, ea = sb.effective_bid, sb.effective_ask
        mark_s = sb.mark_spread
        if urgency == "URGENT":
            slip = TICK_SIZE * 6
            p = round_to_tick((ea if ea is not None else mark_s) + slip, TICK_SIZE) if side is Side.BUY else round_to_tick((eb if eb is not None else mark_s) - slip, TICK_SIZE)
            _, fills = exchange.submit_spread_order(self.agent_id, pair_id, side, qty, OrderType.IOC, spread_price=p)
            return fills
        if urgency == "PATIENT":
            p = eb if (side is Side.BUY and eb is not None) else (ea if (side is Side.SELL and ea is not None) else mark_s)
            _, fills = exchange.submit_spread_order(self.agent_id, pair_id, side, qty, OrderType.POST_ONLY, spread_price=round_to_tick(p, TICK_SIZE))
            return fills
        if side is Side.BUY and ea is not None and ea <= mark_s + TICK_SIZE * 4:
            _, fills = exchange.submit_spread_order(self.agent_id, pair_id, side, qty, OrderType.IOC, spread_price=ea)
            return fills
        if side is Side.SELL and eb is not None and eb >= mark_s - TICK_SIZE * 4:
            _, fills = exchange.submit_spread_order(self.agent_id, pair_id, side, qty, OrderType.IOC, spread_price=eb)
            return fills
        p = round_to_tick(mark_s + (TICK_SIZE if side is Side.BUY else -TICK_SIZE), TICK_SIZE)
        _, fills = exchange.submit_spread_order(self.agent_id, pair_id, side, qty, OrderType.IOC, spread_price=p)
        return fills

    def _execute_unified_slot_targets(
        self,
        exchange: Exchange,
        snap: MarketSnapshot,
        target_by_slot: Dict[str, int],
        urgency: str = "NORMAL",
        execution_style: Optional[str] = None,
        max_slice_qty: int = 45,
        spread_slice_cap: int = 35,
        frac: float = 0.25,
        min_band: int = 5,
    ) -> None:
        """Unified router across arbitrary active slots: pairs matched adjacent deltas onto native spread books FIRST."""
        acc = exchange.accounts[self.agent_id]
        active_slots = snap.active_slots or TENOR_SLOTS
        working_adj: Dict[str, int] = {s: 0 for s in active_slots}
        active_pairs = getattr(exchange, "active_spread_pairs", SPREAD_PAIRS)

        if self.enable_native_spreads and snap.spread_books:
            for pair_id, nslot, fslot in active_pairs:
                if pair_id not in snap.spread_books:
                    continue
                nsym = snap.slot_to_symbol.get(nslot)
                fsym = snap.slot_to_symbol.get(fslot)
                if not nsym or not fsym or nsym not in snap.contracts or fsym not in snap.contracts:
                    continue
                dn = target_by_slot.get(nslot, 0) - (acc.qty(nsym) + working_adj.get(nslot, 0))
                df = target_by_slot.get(fslot, 0) - (acc.qty(fsym) + working_adj.get(fslot, 0))
                if dn * df < 0:
                    matched = min(abs(dn), abs(df))
                    if matched >= min_band:
                        sgn = 1 if dn > 0 else -1
                        step = max(min_band, min(matched, spread_slice_cap, int(round(matched * max(frac, 0.28)))))
                        filled = self._execute_spread_delta(
                            exchange, snap, pair_id, sgn * step, urgency=urgency, max_slice_qty=spread_slice_cap
                        )
                        if urgency == "PATIENT" and filled < step:
                            book = exchange.spread_books[pair_id]
                            rem_w = sum(
                                book.orders[oid].remaining
                                for oid in book.agent_orders.get(self.agent_id, ())
                            )
                            working_adj[nslot] = working_adj.get(nslot, 0) + sgn * rem_w
                            working_adj[fslot] = working_adj.get(fslot, 0) - sgn * rem_w

        for slot in active_slots:
            sym = snap.slot_to_symbol.get(slot)
            if not sym or sym not in snap.contracts:
                continue
            delta = target_by_slot.get(slot, 0) - (acc.qty(sym) + working_adj.get(slot, 0))
            if abs(delta) >= min_band:
                sd = int(round(delta * frac))
                if sd == 0:
                    sd = min_band if delta > 0 else -min_band
                self._execute_delta(
                    exchange, snap, sym, sd,
                    urgency=urgency, max_slice_qty=max_slice_qty, execution_style=execution_style,
                )
