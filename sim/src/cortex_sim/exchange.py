"""Clearinghouse, exact fixed-point margin ledger, MTM, liquidation, Insurance Fund, and ADL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .calendar import TradingCalendar
from .orderbook import LimitOrderBook
from .spread_book import CalendarSpreadBook, SpreadFill, SpreadOrder
from .types import (
    AgentRole,
    COTReport,
    ContractSpec,
    MULTIPLIER,
    MarketSnapshot,
    Order,
    OrderStatus,
    OrderType,
    Position,
    SCALE,
    SPREAD_PAIRS,
    Side,
    SpreadBookSnapshot,
    TICK_SIZE,
    Trade,
    build_spread_pairs_for_slots,
    round_to_tick,
    usd_to_micro,
)


@dataclass
class FuturesAccount:
    agent_id: str
    wallet_balance: int            # exact micro-USD cash in exchange margin wallet
    net_deposits: int = 0          # cumulative subsequent deposits minus withdrawals
    positions: Dict[str, Position] = field(default_factory=dict)
    fees_paid: int = 0             # cumulative net fees paid (negative if net rebates)
    realized_pnl: int = 0          # cumulative realized + MTM variation margin + settlement PnL
    liquidation_count: int = 0
    adl_haircut_paid: int = 0
    is_bankrupt: bool = False
    ever_bankrupt: bool = False

    def qty(self, symbol: str) -> int:
        pos = self.positions.get(symbol)
        return pos.qty if pos is not None else 0

    def total_abs_qty(self) -> int:
        return sum(abs(p.qty) for p in self.positions.values())


@dataclass(frozen=True)
class LiquidationEvent:
    day_idx: int
    slice_idx: int
    agent_id: str
    equity_before: int
    mm_before: int
    contracts_closed: int
    deficit_micro: int
    covered_by_if: int
    covered_by_adl: int
    adl_takeover_qty: int


@dataclass
class ExchangeConfig:
    base_im_rate: float = 0.15
    base_mm_rate: float = 0.08
    near_expiry_dte: int = 10
    near_im_rate: float = 0.20
    near_mm_rate: float = 0.11
    spread_discount: float = 0.60   # 60% discount on matched opposite-side legs across tenors
    maker_fee_bps: float = -0.5     # rebate
    taker_fee_bps: float = 2.0      # fee
    if_fee_share: float = 0.20      # share of net positive exchange fee routed to Insurance Fund
    daily_limit_pct: float = 0.12
    collar_pct: float = 0.08
    init_insurance_fund_usd: float = 5_000_000.0
    settlement_avg_days: int = 5
    # v4 extensions (defaulted False so legacy v3 tests are unchanged)
    enable_native_spreads: bool = False
    spread_fee_discount: float = 0.50   # 50% fee discount on native calendar spread fills
    fast_ema: bool = False
    # v4.3 institutional mechanism extensions (all defaulted to pure cash / legacy behavior)
    warehouse_collateral_mode: str = "none"   # none | im_only | im_plus_vm_repo | loose_no_haircut
    warehouse_im_offset: float = 0.75         # fraction of IM offset by verified compute warehouse receipts
    warehouse_mm_offset: float = 0.50         # fraction of MM offset by physical collateral lien
    m1_expiry_pos_limit_share: Optional[float] = None  # e.g. 0.15 of front-month OI when DTE <= 10
    m1_expiry_pos_limit_floor: int = 160      # minimum front-month contract cap before share limit binds


class Exchange:
    """Closed zero-sum futures exchange & clearinghouse using exact integer micro-USD."""

    def __init__(self, calendar: TradingCalendar, config: Optional[ExchangeConfig] = None) -> None:
        self.calendar = calendar
        self.config = config or ExchangeConfig()
        self.books: Dict[str, LimitOrderBook] = {}
        self.spread_books: Dict[str, CalendarSpreadBook] = {}
        self.accounts: Dict[str, FuturesAccount] = {}
        self.insurance_fund: int = usd_to_micro(self.config.init_insurance_fund_usd)
        self.fee_pool: int = 0
        self.initial_capital: int = self.insurance_fund
        self._next_order_id: int = 1
        self._next_trade_id: int = 1
        self._seq: int = 1
        self.day_idx: int = 0
        self.slice_idx: int = 0
        self.trades_log: List[Trade] = []
        self.liquidations: List[LiquidationEvent] = []
        self.last_settlements: Dict[str, int] = {}
        self.daily_mtm_volume: int = 0
        self.total_spread_volume: int = 0
        self.implied_spread_volume: int = 0
        self.checked_spread_orders: int = 0
        self.filled_spread_orders: int = 0
        # v4.3 Warehouse Receipt collateral & expiry position limit state
        self.pledged_short_contracts: Dict[str, int] = {}
        self.pos_limit_exempt_agents: set[str] = set()
        self.bona_fide_hedge_caps: Dict[str, tuple[Side, int]] = {}
        self.pos_limit_rejections: int = 0
        self.pos_limit_rejections_by_agent: Dict[str, int] = {}
        self.intraday_margin_hook: Optional[Callable[[str], float]] = None
        self.default_cure_hook: Optional[Callable[[str, int], int]] = None
        self.active_spread_pairs: tuple[tuple[str, str, str], ...] = build_spread_pairs_for_slots(calendar.slot_names)

    def register_account(self, agent_id: str, initial_cash_usd: float) -> FuturesAccount:
        if agent_id in self.accounts:
            raise ValueError(f"Duplicate account: {agent_id}")
        cash = usd_to_micro(initial_cash_usd)
        acc = FuturesAccount(agent_id=agent_id, wallet_balance=cash)
        self.accounts[agent_id] = acc
        self.initial_capital += cash
        return acc

    def deposit(self, agent_id: str, amount_micro: int) -> None:
        if amount_micro <= 0:
            return
        acc = self.accounts[agent_id]
        acc.wallet_balance += amount_micro
        acc.net_deposits += amount_micro

    def withdraw(self, agent_id: str, amount_micro: int) -> int:
        if amount_micro <= 0:
            return 0
        acc = self.accounts[agent_id]
        avail = max(0, self.available_margin(agent_id))
        actual = min(amount_micro, avail, max(0, acc.wallet_balance))
        acc.wallet_balance -= actual
        acc.net_deposits -= actual
        return actual

    def list_contract(self, spec: ContractSpec, init_price_micro: int) -> None:
        if spec.symbol in self.books:
            return
        self.books[spec.symbol] = LimitOrderBook(
            spec=spec,
            init_price=init_price_micro,
            daily_limit_pct=self.config.daily_limit_pct,
            collar_pct=self.config.collar_pct,
            fast_ema=self.config.fast_ema,
            close_capacity=self._close_capacity,
        )
        self.last_settlements[spec.symbol] = self.books[spec.symbol].prev_settlement

    def sync_spread_books(self, day_idx: int) -> None:
        """Align native calendar spread books to today's active contract slot mapping."""
        if not self.config.enable_native_spreads:
            return
        s2sym, _ = self.calendar.slot_map(day_idx)
        for pair_id, near_slot, far_slot in self.active_spread_pairs:
            nsym = s2sym.get(near_slot)
            fsym = s2sym.get(far_slot)
            if not nsym or not fsym or nsym not in self.books or fsym not in self.books:
                continue
            sb = self.spread_books.get(pair_id)
            if sb is None:
                self.spread_books[pair_id] = CalendarSpreadBook(pair_id, near_slot, far_slot, nsym, fsym)
            else:
                sb.reset_for_symbols(nsym, fsym)

    def _margin_rates(self, symbol: str) -> Tuple[float, float]:
        dte = self.calendar.dte(symbol, self.day_idx)
        if dte <= self.config.near_expiry_dte:
            return self.config.near_im_rate, self.config.near_mm_rate
        return self.config.base_im_rate, self.config.base_mm_rate

    def unrealized_pnl(self, agent_id: str) -> int:
        acc = self.accounts[agent_id]
        total = 0
        for sym, pos in acc.positions.items():
            if pos.qty != 0 and sym in self.books:
                total += pos.unrealized_pnl(self.books[sym].mark_price, MULTIPLIER)
        return total

    def equity(self, agent_id: str) -> int:
        return self.accounts[agent_id].wallet_balance + self.unrealized_pnl(agent_id)

    def position_margins(
        self, agent_id: str, deltas: Optional[Dict[str, int]] = None,
    ) -> Tuple[int, int]:
        """Return (initial_margin, maintenance_margin) in micro-USD with cross-month spread offset & warehouse collateral."""
        acc = self.accounts[agent_id]
        long_im = short_im = 0
        long_mm = short_mm = 0
        net_short_qty = 0
        total_short_qty = 0
        quantities = list((s, acc.qty(s) + deltas.get(s, 0)) for s in self.books) if deltas else list(
            (s, p.qty) for s, p in acc.positions.items()
        )
        for sym, qty in quantities:
            if qty == 0 or sym not in self.books:
                continue
            mark = self.books[sym].mark_price
            im_r, mm_r = self._margin_rates(sym)
            notional = abs(qty) * mark * MULTIPLIER
            im = int(notional * im_r)
            mm = int(notional * mm_r)
            if qty > 0:
                long_im += im
                long_mm += mm
                net_short_qty -= qty
            else:
                short_im += im
                short_mm += mm
                net_short_qty += abs(qty)
                total_short_qty += abs(qty)
        disc = self.config.spread_discount
        matched_im = min(long_im, short_im)
        matched_mm = min(long_mm, short_mm)
        net_im = long_im + short_im - int(matched_im * 2.0 * disc)
        net_mm = long_mm + short_mm - int(matched_mm * 2.0 * disc)

        # v4.3 Verified Compute Warehouse Receipt Collateral Relief (strictly for matched physical short hedges!)
        wh_mode = self.config.warehouse_collateral_mode
        pledged_cap = self.pledged_short_contracts.get(agent_id, 0)
        if wh_mode != "none" and pledged_cap > 0 and net_short_qty > 0 and total_short_qty > 0:
            covered_frac = min(1.0, min(net_short_qty, pledged_cap) / float(total_short_qty))
            im_off = 0.92 if wh_mode == "loose_no_haircut" else self.config.warehouse_im_offset
            mm_off = 0.85 if wh_mode == "loose_no_haircut" else self.config.warehouse_mm_offset
            # Relief applies strictly to the unmatched short-hedge portion covered by pledged GPU warehouse receipts
            unmatched_short_im = max(0, short_im - matched_im)
            unmatched_short_mm = max(0, short_mm - matched_mm)
            net_im -= int(unmatched_short_im * covered_frac * im_off)
            net_mm -= int(unmatched_short_mm * covered_frac * mm_off)
        return max(0, net_im), max(0, net_mm)

    def frozen_order_margin(self, agent_id: str) -> int:
        """Conservative IM estimate for open non-reduce-only resting orders (using worst of buy/sell per symbol)."""
        acc = self.accounts[agent_id]
        frozen = 0
        for sym, book in self.books.items():
            oids = book.agent_orders.get(agent_id)
            if not oids:
                continue
            im_r, _ = self._margin_rates(sym)
            buy_not = sell_not = 0
            cur_q = acc.qty(sym)
            for oid in oids:
                o = book.orders.get(oid)
                if o is None or o.reduce_only or o.remaining <= 0:
                    continue
                if o.side is Side.BUY:
                    buy_not += o.remaining * o.price * MULTIPLIER
                else:
                    sell_not += o.remaining * o.price * MULTIPLIER
            # Only charge incremental margin beyond existing opposite position for same-symbol quotes
            # (essential so two-sided MMs don't get double-charged)
            current = cur_q * book.mark_price * MULTIPLIER
            worst_not = max(0, buy_not + min(current, 0), sell_not - max(current, 0))
            frozen += int(worst_not * im_r)
        for sb in self.spread_books.values():
            for oid in sb.agent_orders.get(agent_id, ()):
                frozen += sb.orders[oid].frozen()
        return frozen

    def available_margin(self, agent_id: str) -> int:
        im, _ = self.position_margins(agent_id)
        frozen = self.frozen_order_margin(agent_id)
        return self.equity(agent_id) - im - frozen

    def _close_capacity(self, order: Order) -> int:
        pos = self.accounts[order.agent_id].qty(order.symbol)
        return max(0, pos if order.side is Side.SELL else -pos)

    def _trim_reduce_only(self, agent_id: str, symbol: str) -> None:
        """Remove stale exits after an outright, spread or ADL changes inventory."""
        book = self.books[symbol]
        ids = book.agent_orders.get(agent_id)
        if not ids:
            return
        exits = [book.orders[i] for i in ids if book.orders[i].reduce_only]
        if not exits:
            return
        left = abs(self.accounts[agent_id].qty(symbol))
        for o in sorted(exits, key=lambda r: (r.price if r.side is Side.SELL else -r.price, r.timestamp)):
            if not left or not self._close_capacity(o):
                book.cancel(o.order_id)
            else:
                o.remaining = min(o.remaining, left)
                left -= o.remaining

    def _is_reducing(self, agent_id: str, symbol: str, side: Side, qty: int) -> bool:
        cur = self.accounts[agent_id].qty(symbol)
        if side is Side.BUY and cur < 0 and qty <= -cur:
            return True
        if side is Side.SELL and cur > 0 and qty <= cur:
            return True
        return False

    def _compute_fee(self, price: int, qty: int, bps: float) -> int:
        # Exact integer micro-USD fee (rounded to nearest micro-USD)
        return int(round(price * qty * MULTIPLIER * bps / 10_000.0))

    def _apply_fill(self, agent_id: str, symbol: str, side: Side, price: int, qty: int) -> None:
        """Apply fill to account's exact-basis position; splits sign-flipping fills cleanly."""
        acc = self.accounts[agent_id]
        pos = acc.positions.get(symbol)
        if pos is None:
            pos = Position(symbol=symbol)
            acc.positions[symbol] = pos

        dq = qty if side is Side.BUY else -qty
        # Same sign or opening from flat
        if pos.qty == 0 or (pos.qty > 0 and dq > 0) or (pos.qty < 0 and dq < 0):
            pos.qty += dq
            pos.notional_basis += dq * price * MULTIPLIER
            return

        # Closing part or all of existing position
        close_qty = min(abs(pos.qty), abs(dq))
        if pos.qty > 0:
            released_nb = (pos.notional_basis * close_qty) // pos.qty
            realized = close_qty * price * MULTIPLIER - released_nb
            pos.qty -= close_qty
            pos.notional_basis -= released_nb
        else:
            released_nb = -(((-pos.notional_basis) * close_qty) // (-pos.qty))
            realized = -(close_qty * price * MULTIPLIER + released_nb)
            pos.qty += close_qty
            pos.notional_basis -= released_nb

        acc.wallet_balance += realized
        acc.realized_pnl += realized

        rem_qty = abs(dq) - close_qty
        if rem_qty > 0:
            rem_dq = rem_qty if dq > 0 else -rem_qty
            pos.qty += rem_dq
            pos.notional_basis += rem_dq * price * MULTIPLIER
        elif pos.qty == 0:
            pos.notional_basis = 0
            acc.positions.pop(symbol, None)
        self._trim_reduce_only(agent_id, symbol)

    def _settle_trade(self, trade: Trade) -> None:
        if trade.aggressor_side is Side.BUY:
            taker_id, maker_id = trade.buyer_id, trade.seller_id
        else:
            taker_id, maker_id = trade.seller_id, trade.buyer_id

        self._apply_fill(trade.buyer_id, trade.symbol, Side.BUY, trade.price, trade.qty)
        self._apply_fill(trade.seller_id, trade.symbol, Side.SELL, trade.price, trade.qty)

        maker_fee = self._compute_fee(trade.price, trade.qty, self.config.maker_fee_bps)
        taker_fee = self._compute_fee(trade.price, trade.qty, self.config.taker_fee_bps)
        self.accounts[maker_id].wallet_balance -= maker_fee
        self.accounts[maker_id].fees_paid += maker_fee
        self.accounts[taker_id].wallet_balance -= taker_fee
        self.accounts[taker_id].fees_paid += taker_fee

        net_fee = maker_fee + taker_fee
        if net_fee > 0:
            if_share = int(net_fee * self.config.if_fee_share)
            self.insurance_fund += if_share
            self.fee_pool += net_fee - if_share
        else:
            self.fee_pool += net_fee

    def _recompute_open_interest(self, symbol: str) -> None:
        book = self.books.get(symbol)
        if book is None:
            return
        book.open_interest = sum(
            p.qty for acc in self.accounts.values() if (p := acc.positions.get(symbol)) is not None and p.qty > 0
        )

    def _record_pos_limit_rejection(self, agent_id: str) -> None:
        self.pos_limit_rejections += 1
        self.pos_limit_rejections_by_agent[agent_id] = self.pos_limit_rejections_by_agent.get(agent_id, 0) + 1

    def _near_expiry_pos_limit_cap(self, agent_id: str, symbol: str, side: Side, qty: int) -> int:
        """Return max allowed contracts in [0, qty] under front-month near-expiry position limit & bona-fide hedge exemption."""
        pos_lim_share = self.config.m1_expiry_pos_limit_share
        if (
            pos_lim_share is None
            or qty <= 0
            or agent_id in self.pos_limit_exempt_agents
            or self._is_reducing(agent_id, symbol, side, qty)
            or self.calendar.dte(symbol, self.day_idx) > self.config.near_expiry_dte
        ):
            return qty
        book = self.books.get(symbol)
        if book is None:
            return 0
        spec_cap = max(self.config.m1_expiry_pos_limit_floor, int(book.open_interest * pos_lim_share))
        bf = self.bona_fide_hedge_caps.get(agent_id)
        dir_cap = max(spec_cap, bf[1]) if (bf is not None and bf[0] is side) else spec_cap
        cur_q = self.accounts[agent_id].qty(symbol)
        if side is Side.BUY:
            allowed = max(0, dir_cap - cur_q)
        else:
            allowed = max(0, dir_cap + cur_q)
        return min(qty, allowed)

    def submit_order(
        self,
        agent_id: str,
        symbol: str,
        side: Side,
        qty: int,
        order_type: OrderType = OrderType.LIMIT,
        price: int = 0,
        reduce_only: bool = False,
        is_liquidation: bool = False,
    ) -> Tuple[Order, List[Trade]]:
        book = self.books.get(symbol)
        if book is None or qty <= 0:
            dummy = Order(0, agent_id, symbol, side, order_type, price, qty, 0, self._seq, status=OrderStatus.REJECTED)
            return dummy, []

        acc = self.accounts[agent_id]
        if acc.is_bankrupt and not is_liquidation:
            dummy = Order(0, agent_id, symbol, side, order_type, price, qty, 0, self._seq, status=OrderStatus.REJECTED)
            return dummy, []

        # Clip reduce_only orders to exact opposite position size
        if reduce_only:
            cur = acc.qty(symbol)
            max_close = (-cur) if (side is Side.BUY and cur < 0) else (cur if (side is Side.SELL and cur > 0) else 0)
            if max_close <= 0:
                dummy = Order(0, agent_id, symbol, side, order_type, price, qty, 0, self._seq, status=OrderStatus.REJECTED)
                return dummy, []
            qty = min(qty, max_close)

        # v4.3 Front-month near-expiry position limit (CORTEX anti-cornering / anti-manipulation governance)
        if not is_liquidation and not reduce_only:
            allowed = self._near_expiry_pos_limit_cap(agent_id, symbol, side, qty)
            if allowed <= 0:
                self._record_pos_limit_rejection(agent_id)
                dummy = Order(0, agent_id, symbol, side, order_type, price, qty, 0, self._seq, status=OrderStatus.REJECTED)
                return dummy, []
            qty = allowed

        # Margin check for risk-increasing orders
        if not is_liquidation and not reduce_only and not self._is_reducing(agent_id, symbol, side, qty):
            ref_p = book.mark_price if order_type is OrderType.MARKET else max(book.limit_down, min(book.limit_up, price))
            im_r, _ = self._margin_rates(symbol)
            req_im = int(qty * ref_p * MULTIPLIER * im_r)
            # Apply spread discount credit if adding opposite to net portfolio direction
            net_q = sum(p.qty for p in acc.positions.values())
            if (net_q > 0 and side is Side.SELL) or (net_q < 0 and side is Side.BUY):
                req_im = int(req_im * (1.0 - self.config.spread_discount))
            # Apply warehouse receipt IM offset when shorting within verified pledged capacity
            elif side is Side.SELL and self.config.warehouse_collateral_mode != "none":
                pledged_cap = self.pledged_short_contracts.get(agent_id, 0)
                if pledged_cap > 0 and max(0, -net_q) < pledged_cap:
                    im_off = 0.92 if self.config.warehouse_collateral_mode == "loose_no_haircut" else self.config.warehouse_im_offset
                    req_im = int(req_im * (1.0 - im_off))
            if self.available_margin(agent_id) < req_im:
                dummy = Order(0, agent_id, symbol, side, order_type, price, qty, 0, self._seq, status=OrderStatus.REJECTED)
                return dummy, []

        oid = self._next_order_id
        self._next_order_id += 1
        ts = self._seq
        self._seq += 1
        order = Order(
            order_id=oid,
            agent_id=agent_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            price=price,
            qty=qty,
            remaining=qty,
            timestamp=ts,
            reduce_only=reduce_only,
            is_liquidation=is_liquidation,
        )

        trades, _, self._next_trade_id = book.process_order(order, self._next_trade_id, self.day_idx, self.slice_idx)
        if trades:
            for tr in trades:
                self._settle_trade(tr)
            self._recompute_open_interest(symbol)
        if order.reduce_only and order.remaining and order.order_id in book.orders:
            self._trim_reduce_only(agent_id, symbol)
        return order, trades

    def cancel_order(self, symbol: str, order_id: int) -> Optional[Order]:
        book = self.books.get(symbol)
        return book.cancel(order_id) if book is not None else None

    def cancel_all_for_agent(self, agent_id: str) -> None:
        for book in self.books.values():
            book.cancel_agent_orders(agent_id)
        for sb in self.spread_books.values():
            sb.cancel_agent_orders(agent_id)

    def cancel_for_agent_symbol(self, agent_id: str, symbol: str) -> None:
        book = self.books.get(symbol)
        if book is not None:
            book.cancel_agent_orders(agent_id)

    def cancel_spread_for_agent_pair(self, agent_id: str, pair_id: str) -> None:
        sb = self.spread_books.get(pair_id)
        if sb is not None:
            sb.cancel_agent_orders(agent_id)

    def cancel_all_resting_orders(self) -> None:
        """EOD Day-order sweep: clear all unfilled intraday resting orders so zero ghost orders cross sessions."""
        for book in self.books.values():
            book.clear_all()
        for sb in self.spread_books.values():
            sb.clear_all()

    @staticmethod
    def _leg_prices(nb: LimitOrderBook, fb: LimitOrderBook, spread: int) -> Optional[Tuple[int, int]]:
        """Find a feasible pair without ever changing the matched spread."""
        low = max(nb.limit_down, fb.limit_down + spread)
        high = min(nb.limit_up, fb.limit_up + spread)
        if low > high or spread % TICK_SIZE:
            return None
        mid = round_to_tick((nb.mark_price + fb.mark_price + spread) // 2, TICK_SIZE)
        near = max(low, min(high, mid))
        return near, near - spread

    def _spread_budget(
        self, order: SpreadOrder, sb: CalendarSpreadBook, qty: int,
        near_price: int, far_price: int, *, maker: bool, implied: bool = False,
    ) -> Optional[int]:
        """Check the actual post-fill portfolio, not just the sign of the near leg.

        Returns an incremental reservation in micro-USD, or None on rejection.
        Favorable unexecuted price moves and maker rebates do not fund other quotes.
        The maker may release only the part of its own reservation being filled.
        """
        aid = order.agent_id
        acc = self.accounts[aid]
        if acc.is_bankrupt:
            return None
        n, f = sb.near_symbol, sb.far_symbol
        dq = qty if order.side is Side.BUY else -qty
        im, _ = self.position_margins(aid)
        after, _ = self.position_margins(aid, {n: dq, f: -dq})
        mark = self.books[n].mark_price - self.books[f].mark_price
        loss = max(0, dq * ((near_price - far_price) - mark) * MULTIPLIER)
        rate = self.config.maker_fee_bps if maker else self.config.taker_fee_bps
        if implied:
            fee = self._compute_fee(near_price, qty, rate) + self._compute_fee(far_price, qty, rate)
        else:
            fee = self._compute_fee(near_price + far_price, qty, rate * (1.0 - self.config.spread_fee_discount))
        required = after + loss + max(0, fee)
        frozen = self.frozen_order_margin(aid)
        if maker:
            frozen -= order.frozen() - order.frozen(qty)
        if required + frozen > self.equity(aid):
            # Always allow a genuine two-leg exit that reduces margin risk.
            opposite = Side.SELL if order.side is Side.BUY else Side.BUY
            close_both = self._is_reducing(aid, n, order.side, qty) and self._is_reducing(aid, f, opposite, qty)
            if not (close_both and required <= im):
                return None
        return max(0, required - im)

    def _settle_spread_fill(self, fill: SpreadFill, near_sym: str, far_sym: str) -> bool:
        """Settle an exact native spread. Reject an infeasible pair without touching the ledger."""
        nb = self.books.get(near_sym)
        fb = self.books.get(far_sym)
        if nb is None or fb is None or fill.qty <= 0:
            return False
        prices = self._leg_prices(nb, fb, fill.spread_price)
        if prices is None:
            return False
        p_near, p_far = prices

        # Buyer of spread buys near & sells far; seller of spread sells near & buys far
        self._apply_fill(fill.buyer_id, near_sym, Side.BUY, p_near, fill.qty)
        self._apply_fill(fill.seller_id, near_sym, Side.SELL, p_near, fill.qty)
        self._apply_fill(fill.buyer_id, far_sym, Side.SELL, p_far, fill.qty)
        self._apply_fill(fill.seller_id, far_sym, Side.BUY, p_far, fill.qty)

        # Reduced calendar spread exchange fees (both legs together charged at (1 - discount))
        disc = 1.0 - self.config.spread_fee_discount
        if fill.aggressor_side is Side.BUY:
            taker_id, maker_id = fill.buyer_id, fill.seller_id
        else:
            taker_id, maker_id = fill.seller_id, fill.buyer_id

        maker_fee = self._compute_fee(p_near + p_far, fill.qty, self.config.maker_fee_bps * disc)
        taker_fee = self._compute_fee(p_near + p_far, fill.qty, self.config.taker_fee_bps * disc)
        self.accounts[maker_id].wallet_balance -= maker_fee
        self.accounts[maker_id].fees_paid += maker_fee
        self.accounts[taker_id].wallet_balance -= taker_fee
        self.accounts[taker_id].fees_paid += taker_fee

        net_fee = maker_fee + taker_fee
        if net_fee > 0:
            if_share = int(net_fee * self.config.if_fee_share)
            self.insurance_fund += if_share
            self.fee_pool += net_fee - if_share
        else:
            self.fee_pool += net_fee

        # Update outright books' price discovery & volume telemetry gently
        for b, px, sgn in ((nb, p_near, 1 if fill.aggressor_side is Side.BUY else -1), (fb, p_far, -1 if fill.aggressor_side is Side.BUY else 1)):
            b.last_trade = px
            b.ema_price = (b.ema_price + px * 2) // 3 if self.config.fast_ema else (b.ema_price * 4 + px) // 5
            b.daily_volume += fill.qty
            b.daily_notional += fill.qty * px
            b.signed_volume += fill.qty * sgn
            b.sessions_since_trade = 0
        self._next_trade_id += 2
        self.total_spread_volume += fill.qty
        self._recompute_open_interest(near_sym)
        self._recompute_open_interest(far_sym)
        return True

    def _match_implied(
        self, parent: SpreadOrder, sb: CalendarSpreadBook, remaining: int,
    ) -> int:
        """Take a pair of firm top-of-book quotes or do nothing.

        Both FIFO plans, collars, price and combined margin are validated first.
        In this serial matching loop no callbacks, risk checks or new orders can
        arrive between the two commits. Each leg still pays its outright fee.
        """
        nb, fb = self.books[sb.near_symbol], self.books[sb.far_symbol]
        buy = parent.side is Side.BUY
        pn = nb.best_ask() if buy else nb.best_bid()
        pf = fb.best_bid() if buy else fb.best_ask()
        if pn is None or pf is None:
            return 0
        if parent.order_type is not OrderType.MARKET:
            spread = pn - pf
            if (buy and spread > parent.price) or (not buy and spread < parent.price):
                return 0
        if not (nb.accepts_price(pn) and fb.accepts_price(pf)):
            return 0
        far_side = Side.SELL if buy else Side.BUY
        near = Order(self._next_order_id, parent.agent_id, nb.symbol, parent.side,
                     OrderType.IOC, pn, remaining, remaining, self._seq)
        far = Order(self._next_order_id + 1, parent.agent_id, fb.symbol, far_side,
                    OrderType.IOC, pf, remaining, remaining, self._seq + 1)
        n_plan = nb.plan_level(near, pn, [])
        f_plan = fb.plan_level(far, pf, [])
        n_total = sum(q for _, q in n_plan)
        f_total = sum(q for _, q in f_plan)
        take = min(n_total, f_total)
        if not take or self._spread_budget(parent, sb, take, pn, pf, maker=False, implied=True) is None:
            return 0
        near.qty = near.remaining = far.qty = far.remaining = take
        if n_total != take:
            n_plan = nb.plan_level(near, pn, [])
        if f_total != take:
            f_plan = fb.plan_level(far, pf, [])
        self._next_order_id += 2
        self._seq += 2
        trades: List[Trade] = []
        for book, leg, plan in ((nb, near, n_plan), (fb, far, f_plan)):
            self._next_trade_id = book.commit_level(
                leg, plan, self._next_trade_id, self.day_idx, self.slice_idx, trades, [],
            )
        for tr in trades:
            self._settle_trade(tr)
        self._recompute_open_interest(nb.symbol)
        self._recompute_open_interest(fb.symbol)
        sb.daily_volume += take
        self.total_spread_volume += take
        self.implied_spread_volume += take
        return take

    def submit_spread_order(
        self,
        agent_id: str,
        pair_id: str,
        side: Side,
        qty: int,
        order_type: OrderType = OrderType.LIMIT,
        spread_price: int = 0,
    ) -> Tuple[Optional[SpreadOrder], int]:
        """Submit a native calendar spread order with zero legging risk & exact zero-sum settlement."""
        if not self.config.enable_native_spreads or qty <= 0:
            return None, 0
        sb = self.spread_books.get(pair_id)
        if sb is None:
            return None, 0
        nb = self.books.get(sb.near_symbol)
        fb = self.books.get(sb.far_symbol)
        if nb is None or fb is None:
            return None, 0
        acc = self.accounts[agent_id]
        if acc.is_bankrupt:
            return None, 0

        far_side = Side.SELL if side is Side.BUY else Side.BUY
        allow_n = self._near_expiry_pos_limit_cap(agent_id, sb.near_symbol, side, qty)
        allow_f = self._near_expiry_pos_limit_cap(agent_id, sb.far_symbol, far_side, qty)
        allowed_sp = min(qty, allow_n, allow_f)
        if allowed_sp <= 0:
            self._record_pos_limit_rejection(agent_id)
            return None, 0
        qty = allowed_sp

        before_n, before_f = acc.qty(sb.near_symbol), acc.qty(sb.far_symbol)

        if order_type is not OrderType.MARKET:
            spread_price = round_to_tick(spread_price, TICK_SIZE)
            if abs(spread_price) > max(TICK_SIZE * 20, int(fb.mark_price * 0.45)):
                return None, 0
            if order_type in (OrderType.LIMIT, OrderType.POST_ONLY) and self._leg_prices(nb, fb, spread_price) is None:
                return None, 0

        oid = self._next_order_id
        self._next_order_id += 1
        ts = self._seq
        self._seq += 1
        sorder = SpreadOrder(
            order_id=oid,
            agent_id=agent_id,
            pair_id=pair_id,
            side=side,
            order_type=order_type,
            price=round_to_tick(spread_price, TICK_SIZE) if order_type is not OrderType.MARKET else 0,
            qty=qty,
            remaining=qty,
            timestamp=ts,
        )
        def settle(fill: SpreadFill, resting: SpreadOrder) -> Optional[int]:
            prices = self._leg_prices(nb, fb, fill.spread_price)
            if prices is None:
                return resting.order_id
            r_far_side = Side.SELL if resting.side is Side.BUY else Side.BUY
            if (
                self._near_expiry_pos_limit_cap(resting.agent_id, sb.near_symbol, resting.side, fill.qty) < fill.qty
                or self._near_expiry_pos_limit_cap(resting.agent_id, sb.far_symbol, r_far_side, fill.qty) < fill.qty
            ):
                self._record_pos_limit_rejection(resting.agent_id)
                return resting.order_id
            if (
                self._near_expiry_pos_limit_cap(sorder.agent_id, sb.near_symbol, side, fill.qty) < fill.qty
                or self._near_expiry_pos_limit_cap(sorder.agent_id, sb.far_symbol, far_side, fill.qty) < fill.qty
            ):
                self._record_pos_limit_rejection(sorder.agent_id)
                return sorder.order_id
            if self._spread_budget(resting, sb, fill.qty, *prices, maker=True) is None:
                return resting.order_id
            if self._spread_budget(sorder, sb, fill.qty, *prices, maker=False) is None:
                return sorder.order_id
            if not self._settle_spread_fill(fill, sb.near_symbol, sb.far_symbol):
                raise RuntimeError("Approved spread could not settle")
            return None

        fills = sb.process_order(sorder, settle=settle)
        filled_qty = sum(fl.qty for fl in fills)
        if sorder.order_id in sb.orders:
            # Recompute after any partial matches. The new order still has a
            # zero reservation at this point, so it cannot charge itself twice.
            prices = self._leg_prices(nb, fb, sorder.price)
            if prices is None:
                raise RuntimeError("Infeasible resting spread price")
            reserve = self._spread_budget(sorder, sb, sorder.remaining, *prices, maker=True)
            if reserve is None:
                sb.cancel(sorder.order_id)
                if not filled_qty:
                    sorder.status = OrderStatus.REJECTED
            else:
                sorder.reserve_micro = (reserve * qty + sorder.remaining - 1) // sorder.remaining

        if order_type in (OrderType.IOC, OrderType.MARKET) and filled_qty < qty:
            filled_qty += self._match_implied(sorder, sb, qty - filled_qty)
            if filled_qty == qty:
                sorder.status = OrderStatus.FILLED
            elif filled_qty:
                sorder.status = OrderStatus.CANCELLED  # any IOC residual is cancelled
            sorder.remaining = 0
        dn = acc.qty(sb.near_symbol) - before_n
        df = acc.qty(sb.far_symbol) - before_f
        expected = filled_qty if side is Side.BUY else -filled_qty
        if (dn, df) != (expected, -expected) or (sorder.status is OrderStatus.FILLED) != (filled_qty == qty):
            raise AssertionError(
                f"Inconsistent spread execution day={self.day_idx} order={oid} "
                f"reported={filled_qty} legs=({dn},{df}) status={sorder.status}"
            )
        self.checked_spread_orders += 1
        self.filled_spread_orders += int(filled_qty > 0)
        return sorder, filled_qty

    def refresh_all_mark_prices(self) -> None:
        for book in self.books.values():
            book.refresh_mark_price()

    def _adl_takeover_position(self, agent_id: str, symbol: str) -> int:
        """Directly transfer uncloseable bankrupt position to opposite-side holders at mark price (zero fee)."""
        acc = self.accounts[agent_id]
        pos = acc.positions.get(symbol)
        if pos is None or pos.qty == 0:
            return 0
        book = self.books[symbol]
        mark = book.mark_price
        need_side = Side.SELL if pos.qty > 0 else Side.BUY
        rem = abs(pos.qty)
        closed = 0

        # Prioritize opposite-side holders with highest unrealized PnL ratio (classic ADL ranking)
        candidates: List[Tuple[float, str]] = []
        for cid, cacc in self.accounts.items():
            if cid == agent_id:
                continue
            cpos = cacc.positions.get(symbol)
            if cpos is None:
                continue
            if (pos.qty > 0 and cpos.qty < 0) or (pos.qty < 0 and cpos.qty > 0):
                ceq = max(1, self.equity(cid))
                upnl = cpos.unrealized_pnl(mark, MULTIPLIER)
                candidates.append((upnl / ceq, cid))
        candidates.sort(reverse=True)

        for _, cid in candidates:
            if rem <= 0:
                break
            cpos = self.accounts[cid].positions[symbol]
            take = min(rem, abs(cpos.qty))
            self._apply_fill(agent_id, symbol, need_side, mark, take)
            opp_side = Side.BUY if need_side is Side.SELL else Side.SELL
            self._apply_fill(cid, symbol, opp_side, mark, take)
            rem -= take
            closed += take
        self._recompute_open_interest(symbol)
        return closed

    def _cover_deficit(self, agent_id: str) -> Tuple[int, int, int]:
        """Cover negative equity of a flattened account from Insurance Fund, then proportional ADL haircut."""
        acc = self.accounts[agent_id]
        eq = self.equity(agent_id)
        if eq >= 0:
            return 0, 0, 0
        deficit = -eq
        from_if = min(deficit, self.insurance_fund)
        self.insurance_fund -= from_if
        acc.wallet_balance += from_if
        rem = deficit - from_if
        from_adl = 0
        if rem > 0:
            eligible = [(self.equity(aid), aid) for aid in self.accounts if aid != agent_id and self.equity(aid) > 0]
            total_pos_eq = sum(e for e, _ in eligible)
            if total_pos_eq > 0:
                eligible.sort(reverse=True)
                allocated = 0
                shares: List[Tuple[str, int]] = []
                for e, aid in eligible:
                    share = min(e, (rem * e) // total_pos_eq)
                    shares.append((aid, share))
                    allocated += share
                leftover = rem - allocated
                idx = 0
                while leftover > 0 and idx < len(shares):
                    aid, sh = shares[idx]
                    cap = self.equity(aid) - sh
                    add = min(leftover, cap)
                    if add > 0:
                        shares[idx] = (aid, sh + add)
                        leftover -= add
                    idx += 1
                for aid, sh in shares:
                    if sh > 0:
                        self.accounts[aid].wallet_balance -= sh
                        self.accounts[aid].adl_haircut_paid += sh
                        from_adl += sh
                acc.wallet_balance += from_adl
        return deficit, from_if, from_adl

    def check_liquidations(self, protected_agents: Optional[set[str]] = None) -> List[LiquidationEvent]:
        """Liquidate any account whose equity < maintenance margin; loop to handle cascading liquidations."""
        events: List[LiquidationEvent] = []
        protected = protected_agents or set()
        for round_idx in range(12):  # bounded cascade rounds
            self.refresh_all_mark_prices()
            breached: List[Tuple[float, str, int, int]] = []
            for aid, acc in self.accounts.items():
                if aid in protected or acc.total_abs_qty() == 0:
                    continue
                _, mm = self.position_margins(aid)
                if mm <= 0:
                    continue
                eq = self.equity(aid)
                if eq < mm:
                    breached.append((eq / mm, aid, eq, mm))
            if not breached:
                break
            breached.sort()  # worst margin ratio first
            any_closed = False
            for _, aid, eq_before, mm_before in breached:
                acc = self.accounts[aid]
                if round_idx >= 1 and self.intraday_margin_hook is not None:
                    self.intraday_margin_hook(aid)
                _, mm_now = self.position_margins(aid)
                eq_now = self.equity(aid)
                if eq_now >= mm_now or acc.total_abs_qty() == 0:
                    continue
                self.cancel_all_for_agent(aid)
                closed_total = 0
                adl_takeover = 0

                # Close largest notional / nearest expiry positions first until healthy or flat
                syms = sorted(
                    list(acc.positions.keys()),
                    key=lambda s: (self.calendar.dte(s, self.day_idx), -abs(acc.qty(s))),
                )
                for sym in syms:
                    q = acc.qty(sym)
                    if q == 0:
                        continue
                    side = Side.SELL if q > 0 else Side.BUY
                    _, trs = self.submit_order(
                        aid, sym, side, abs(q), OrderType.MARKET, reduce_only=True, is_liquidation=True
                    )
                    closed_total += sum(t.qty for t in trs)
                    # If orderbook had zero liquidity (or hit limit) and account is deeply underwater, do ADL takeover
                    rem_q = acc.qty(sym)
                    if rem_q != 0 and self.equity(aid) <= 0:
                        took = self._adl_takeover_position(aid, sym)
                        closed_total += took
                        adl_takeover += took
                    self.refresh_all_mark_prices()
                    _, mm_chk = self.position_margins(aid)
                    if mm_chk == 0 or (self.equity(aid) >= int(mm_chk * 1.15) and self.equity(aid) > 0):
                        break

                # If still negative equity with leftover position, force-close remaining via ADL takeover
                if self.equity(aid) < 0 and acc.total_abs_qty() > 0:
                    for sym in list(acc.positions.keys()):
                        took = self._adl_takeover_position(aid, sym)
                        closed_total += took
                        adl_takeover += took

                deficit = covered_if = covered_adl = 0
                if acc.total_abs_qty() == 0 and self.equity(aid) < 0:
                    if self.default_cure_hook is not None:
                        self.default_cure_hook(aid, -self.equity(aid))
                    if self.equity(aid) < 0:
                        deficit, covered_if, covered_adl = self._cover_deficit(aid)
                        if self.equity(aid) <= 0:
                            acc.is_bankrupt = True
                            acc.ever_bankrupt = True

                if closed_total > 0 or deficit > 0:
                    acc.liquidation_count += 1
                    any_closed = True
                    events.append(
                        LiquidationEvent(
                            day_idx=self.day_idx,
                            slice_idx=self.slice_idx,
                            agent_id=aid,
                            equity_before=eq_before,
                            mm_before=mm_before,
                            contracts_closed=closed_total,
                            deficit_micro=deficit,
                            covered_by_if=covered_if,
                            covered_by_adl=covered_adl,
                            adl_takeover_qty=adl_takeover,
                        )
                    )
            if not any_closed:
                break
        self.liquidations.extend(events)
        return events

    def end_of_day_mtm(self) -> Dict[str, int]:
        """True futures daily variation margin settlement (逐日盯市无负债结算)."""
        self.refresh_all_mark_prices()
        settlements: Dict[str, int] = {}
        for sym, book in self.books.items():
            settle = book.compute_settlement_price()
            settlements[sym] = settle
            book.mark_price = settle
            self.last_settlements[sym] = settle
            for acc in self.accounts.values():
                pos = acc.positions.get(sym)
                if pos is not None and pos.qty != 0:
                    vm = pos.qty * settle * MULTIPLIER - pos.notional_basis
                    acc.wallet_balance += vm
                    acc.realized_pnl += vm
                    pos.notional_basis = pos.qty * settle * MULTIPLIER
            book.update_daily_limits(settle)
        return settlements

    def finalize_post_settlement_deficits(self) -> List[LiquidationEvent]:
        """Cover any flattened account still negative after expiry cash settlement & corporate margin transfers."""
        events: List[LiquidationEvent] = []
        for aid, acc in self.accounts.items():
            if acc.total_abs_qty() == 0 and acc.wallet_balance < 0:
                if self.default_cure_hook is not None:
                    self.default_cure_hook(aid, -acc.wallet_balance)
                if acc.wallet_balance < 0:
                    deficit, c_if, c_adl = self._cover_deficit(aid)
                    if deficit > 0:
                        acc.is_bankrupt = True
                        acc.ever_bankrupt = True
                        self.cancel_all_for_agent(aid)
                        acc.liquidation_count += 1
                        ev = LiquidationEvent(self.day_idx, self.slice_idx, aid, -deficit, 0, 0, deficit, c_if, c_adl, 0)
                        self.liquidations.append(ev)
                        events.append(ev)
        return events

    def settle_expiring_contract(
        self,
        symbol: str,
        final_settlement_price: int,
        cover_deficits: bool = True,
    ) -> List[LiquidationEvent]:
        """Cash-settle and remove an expired contract at exact final settlement price."""
        book = self.books.get(symbol)
        if book is None:
            return []
        book.clear_all()
        for sb in self.spread_books.values():
            if symbol in (sb.near_symbol, sb.far_symbol):
                sb.clear_all()
        fsp = max(TICK_SIZE, round_to_tick(final_settlement_price, TICK_SIZE))
        for acc in self.accounts.values():
            pos = acc.positions.pop(symbol, None)
            if pos is not None and pos.qty != 0:
                pnl = pos.qty * fsp * MULTIPLIER - pos.notional_basis
                acc.wallet_balance += pnl
                acc.realized_pnl += pnl
        self.last_settlements[symbol] = fsp
        del self.books[symbol]
        if cover_deficits:
            return self.finalize_post_settlement_deficits()
        return []

    def reset_daily_stats(self) -> None:
        for book in self.books.values():
            book.reset_daily_stats()
        for sb in self.spread_books.values():
            sb.reset_daily_stats()

    def compute_cot_report(
        self,
        as_of_day: int,
        publish_day: int,
        role_by_agent: Dict[str, AgentRole],
        recent_liq_count_5d: int,
        recent_liq_contracts_5d: int,
        hide_concentration: bool = False,
    ) -> COTReport:
        """Build an anonymized CFTC-style Commitments of Traders snapshot (strictly causal when published with lag)."""
        s2sym, _ = self.calendar.slot_map(as_of_day)
        near_syms = {
            s2sym[s] for s in ("M1", "M2", "G1_M1", "G1_M2", "G2_M1", "G2_M2")
            if s in s2sym
        }
        tot_oi = sum(b.open_interest for b in self.books.values())
        near_oi = sum(self.books[s].open_interest for s in near_syms if s in self.books)

        prod_net = cons_net = fund_net = mm_arb_net = retail_net = 0
        near_shorts: List[int] = []
        near_longs: List[int] = []

        for aid, acc in self.accounts.items():
            role = role_by_agent.get(aid)
            if role is None:
                continue
            net_all = sum(p.qty for p in acc.positions.values())
            if role is AgentRole.NEOCLOUD:
                prod_net += net_all
            elif role is AgentRole.AI_LAB:
                cons_net += net_all
            elif role in (AgentRole.MACRO_FUND, AgentRole.CTA, AgentRole.PREDATOR):
                fund_net += net_all
            elif role in (AgentRole.MARKET_MAKER, AgentRole.ARBITRAGEUR):
                mm_arb_net += net_all
            elif role is AgentRole.RETAIL:
                retail_net += net_all

            near_net = sum(acc.qty(s) for s in near_syms)
            if near_net < 0:
                near_shorts.append(-near_net)
            elif near_net > 0:
                near_longs.append(near_net)

        near_shorts.sort(reverse=True)
        near_longs.sort(reverse=True)
        denom = max(1.0, float(near_oi))
        t1_s = -1.0 if hide_concentration else min(1.0, (near_shorts[0] / denom) if near_shorts else 0.0)
        t2_s = -1.0 if hide_concentration else min(1.0, (sum(near_shorts[:2]) / denom) if near_shorts else 0.0)
        t1_l = -1.0 if hide_concentration else min(1.0, (near_longs[0] / denom) if near_longs else 0.0)
        t2_l = -1.0 if hide_concentration else min(1.0, (sum(near_longs[:2]) / denom) if near_longs else 0.0)

        return COTReport(
            as_of_day=as_of_day,
            publish_day=publish_day,
            total_oi=tot_oi,
            near_oi_m1_m2=near_oi,
            producer_net=prod_net,
            consumer_net=cons_net,
            managed_money_net=fund_net,
            mm_arb_net=mm_arb_net,
            retail_net=retail_net,
            top1_short_share_near=t1_s,
            top2_short_share_near=t2_s,
            top1_long_share_near=t1_l,
            top2_long_share_near=t2_l,
            recent_liq_count_5d=recent_liq_count_5d,
            recent_liq_contracts_5d=recent_liq_contracts_5d,
        )

    def build_snapshot(
        self,
        day_idx: int,
        slice_idx: int,
        spot_index: float,
        spot_history: List[float],
        realized_vol_20d: float,
        fed_rate_public: float,
        retail_sentiment: float,
        cot_report: Optional[COTReport] = None,
        recent_liquidations_5d: int = 0,
        recent_liq_contracts_5d: int = 0,
        kol_sentiment: float = 0.0,
        kol_target_slot: str = "M1",
        public_statements: Optional[List[dict]] = None,
        gen1_spot_index: Optional[float] = None,
        gen2_spot_norm_index: Optional[float] = None,
        gen2_perf_ratio: float = 2.0,
        gen2_market_share: float = 0.0,
        credit_spread_public: float = 0.055,
    ) -> MarketSnapshot:
        s2sym, sym2s = self.calendar.slot_map(day_idx)
        csnaps = {
            sym: self.books[sym].snapshot(sym2s[sym], self.calendar.dte(sym, day_idx))
            for sym in self.calendar.active_symbols(day_idx)
            if sym in self.books
        }
        sp_snaps: Dict[str, SpreadBookSnapshot] = {}
        if self.config.enable_native_spreads:
            for pair_id, sb in self.spread_books.items():
                nb = self.books.get(sb.near_symbol)
                fb = self.books.get(sb.far_symbol)
                if nb is None or fb is None:
                    continue
                nb_bb, nb_ba = nb.best_bid(), nb.best_ask()
                fb_bb, fb_ba = fb.best_bid(), fb.best_ask()
                imp_bid = (nb_bb - fb_ba) if (nb_bb is not None and fb_ba is not None) else None
                imp_ask = (nb_ba - fb_bb) if (nb_ba is not None and fb_bb is not None) else None
                sp_snaps[pair_id] = sb.snapshot(nb.mark_price, fb.mark_price, imp_bid, imp_ask)
        return MarketSnapshot(
            day_idx=day_idx,
            date_str=self.calendar.date_str(day_idx),
            slice_idx=slice_idx,
            spot_index=spot_index,
            spot_history=spot_history,
            contracts=csnaps,
            slot_to_symbol=s2sym,
            symbol_to_slot=sym2s,
            realized_vol_20d=realized_vol_20d,
            fed_rate_public=fed_rate_public,
            retail_sentiment=retail_sentiment,
            spread_books=sp_snaps,
            cot_report=cot_report,
            recent_liquidations_5d=recent_liquidations_5d,
            recent_liq_contracts_5d=recent_liq_contracts_5d,
            kol_sentiment=kol_sentiment,
            kol_target_slot=kol_target_slot,
            public_statements=public_statements or [],
            active_slots=self.calendar.slot_names,
            gen1_spot_index=gen1_spot_index,
            gen2_spot_norm_index=gen2_spot_norm_index,
            gen2_perf_ratio=gen2_perf_ratio,
            gen2_market_share=gen2_market_share,
            credit_spread_public=credit_spread_public,
        )

    def conservation_error(self) -> int:
        """Exact integer micro-USD conservation discrepancy (MUST ALWAYS BE 0)."""
        lhs = sum(self.equity(aid) for aid in self.accounts) + self.fee_pool + self.insurance_fund
        rhs = self.initial_capital + sum(acc.net_deposits for acc in self.accounts.values())
        return lhs - rhs

    def assert_conservation(self, context: str = "") -> None:
        err = self.conservation_error()
        if err != 0:
            raise AssertionError(
                f"EXCHANGE CONSERVATION VIOLATED ({context}): error={err} micro-USD (${err / SCALE:.6f})"
            )
