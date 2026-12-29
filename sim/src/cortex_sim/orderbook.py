"""Exact fixed-point Price-Time Priority Limit Order Book (LOB)."""

from __future__ import annotations

import heapq
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .types import (
    ContractSpec,
    Order,
    OrderBookSnapshot,
    OrderStatus,
    OrderType,
    Side,
    Trade,
    round_to_tick,
)


class LimitOrderBook:
    """Single-contract continuous-auction LOB with strict price-time priority.

    Supports LIMIT, MARKET, IOC, POST_ONLY, Cancel, self-trade prevention (cancel-resting),
    daily price limits, velocity collar, and median Mark Price.
    """

    def __init__(
        self,
        spec: ContractSpec,
        init_price: int,
        daily_limit_pct: float = 0.12,
        collar_pct: float = 0.08,
        fast_ema: bool = False,
        close_capacity: Optional[Callable[[Order], int]] = None,
    ) -> None:
        self.spec = spec
        self.symbol = spec.symbol
        self.daily_limit_pct = daily_limit_pct
        self.collar_pct = collar_pct
        self.fast_ema = fast_ema
        self.close_capacity = close_capacity

        self._bids: Dict[int, Deque[Order]] = {}
        self._asks: Dict[int, Deque[Order]] = {}
        self._bid_heap: List[int] = []   # max-heap via negated price
        self._ask_heap: List[int] = []   # min-heap
        self.orders: Dict[int, Order] = {}
        self.agent_orders: Dict[str, set[int]] = {}

        init_p = max(spec.tick_size, round_to_tick(init_price, spec.tick_size))
        self.prev_settlement: int = init_p
        self.last_trade: Optional[int] = init_p
        self.ema_price: int = init_p
        self.mark_price: int = init_p
        self.limit_down: int = init_p
        self.limit_up: int = init_p
        self.daily_volume: int = 0
        self.daily_notional: int = 0
        self.signed_volume: int = 0
        self.open_interest: int = 0
        self.sessions_since_trade: int = 0
        self.update_daily_limits(init_p)

    def update_daily_limits(self, ref_price: int) -> None:
        ref = max(self.spec.tick_size, round_to_tick(ref_price, self.spec.tick_size))
        self.prev_settlement = ref
        band = max(self.spec.tick_size, round_to_tick(int(ref * self.daily_limit_pct), self.spec.tick_size))
        self.limit_down = max(self.spec.tick_size, ref - band)
        self.limit_up = ref + band
        self.mark_price = max(self.limit_down, min(self.limit_up, self.mark_price))

    def reset_daily_stats(self) -> None:
        if self.daily_volume == 0:
            self.sessions_since_trade += 1
        self.daily_volume = 0
        self.daily_notional = 0
        self.signed_volume = 0

    def _clean_bid_heap(self) -> None:
        while self._bid_heap:
            p = -self._bid_heap[0]
            q = self._bids.get(p)
            if not q:
                heapq.heappop(self._bid_heap)
                self._bids.pop(p, None)
            else:
                break

    def _clean_ask_heap(self) -> None:
        while self._ask_heap:
            p = self._ask_heap[0]
            q = self._asks.get(p)
            if not q:
                heapq.heappop(self._ask_heap)
                self._asks.pop(p, None)
            else:
                break

    def best_bid(self) -> Optional[int]:
        self._clean_bid_heap()
        return -self._bid_heap[0] if self._bid_heap else None

    def best_ask(self) -> Optional[int]:
        self._clean_ask_heap()
        return self._ask_heap[0] if self._ask_heap else None

    def _add_resting(self, order: Order) -> None:
        book = self._bids if order.side is Side.BUY else self._asks
        if order.price not in book:
            book[order.price] = deque()
            if order.side is Side.BUY:
                heapq.heappush(self._bid_heap, -order.price)
            else:
                heapq.heappush(self._ask_heap, order.price)
        book[order.price].append(order)
        self.orders[order.order_id] = order
        self.agent_orders.setdefault(order.agent_id, set()).add(order.order_id)
        order.status = OrderStatus.OPEN if order.remaining == order.qty else OrderStatus.PARTIAL

    def _remove_resting(self, order: Order) -> None:
        book = self._bids if order.side is Side.BUY else self._asks
        q = book.get(order.price)
        if q:
            try:
                q.remove(order)
            except ValueError:
                pass
            if not q:
                book.pop(order.price, None)
        self.orders.pop(order.order_id, None)
        aset = self.agent_orders.get(order.agent_id)
        if aset is not None:
            aset.discard(order.order_id)

    def cancel(self, order_id: int) -> Optional[Order]:
        order = self.orders.get(order_id)
        if order is None:
            return None
        self._remove_resting(order)
        order.status = OrderStatus.CANCELLED
        order.remaining = 0
        return order

    def cancel_agent_orders(self, agent_id: str) -> List[Order]:
        ids = list(self.agent_orders.get(agent_id, ()))
        cancelled: List[Order] = []
        for oid in ids:
            o = self.cancel(oid)
            if o is not None:
                cancelled.append(o)
        return cancelled

    def clear_all(self) -> List[Order]:
        ids = list(self.orders.keys())
        return [o for oid in ids if (o := self.cancel(oid)) is not None]

    def accepts_price(self, price: int, *, relaxed: bool = False) -> bool:
        """Check a tick-aligned execution price against today's band and collar."""
        if not self.limit_down <= price <= self.limit_up:
            return False
        if relaxed:
            return True
        collar = max(
            self.spec.tick_size * 5,
            round_to_tick(int(self.mark_price * self.collar_pct), self.spec.tick_size),
        )
        return abs(price - self.mark_price) <= collar

    def plan_level(
        self, order: Order, price: int, prior_trades: List[Trade],
    ) -> List[Tuple[Order, int]]:
        """Read-only FIFO plan at one price. Zero means cancel the resting order.

        The exchange can prepare both legs of an implied spread before committing
        either. No other order can interleave in this single-threaded engine.
        """
        queue = (self._asks if order.side is Side.BUY else self._bids).get(price, ())
        plan: List[Tuple[Order, int]] = []
        left = order.remaining
        for resting in queue:
            if not left:
                break
            if resting.agent_id == order.agent_id:
                plan.append((resting, 0))
                continue
            take = min(left, resting.remaining)
            if resting.reduce_only and self.close_capacity is not None:
                # The ledger is updated after matching, so include earlier fills
                # against the same maker within this incoming order.
                aid = resting.agent_id
                used = sum(q for r, q in plan if r.agent_id == aid)
                used += sum(t.qty for t in prior_trades if aid in (t.buyer_id, t.seller_id))
                take = min(take, max(0, self.close_capacity(resting) - used))
            plan.append((resting, take))
            left -= take
        return plan

    def commit_level(
        self, order: Order, plan: List[Tuple[Order, int]], next_trade_id: int,
        day_idx: int, slice_idx: int, trades: List[Trade], cancelled: List[Order],
    ) -> int:
        """Apply a prepared price level without a second admission decision."""
        for resting, take in plan:
            if take == 0:
                self.cancel(resting.order_id)
                cancelled.append(resting)
                continue
            price = resting.price
            order.remaining -= take
            resting.remaining -= take
            buyer = order.agent_id if order.side is Side.BUY else resting.agent_id
            seller = resting.agent_id if order.side is Side.BUY else order.agent_id
            trades.append(Trade(
                trade_id=next_trade_id, symbol=self.symbol, price=price, qty=take,
                buyer_id=buyer, seller_id=seller, aggressor_side=order.side,
                maker_order_id=resting.order_id, taker_order_id=order.order_id,
                timestamp=order.timestamp, day_idx=day_idx, slice_idx=slice_idx,
            ))
            next_trade_id += 1
            self.last_trade = price
            if self.fast_ema:
                self.ema_price = (self.ema_price + price * 2) // 3
            else:
                self.ema_price = (self.ema_price * 4 + price) // 5
            self.daily_volume += take
            self.daily_notional += take * price
            self.signed_volume += take if order.side is Side.BUY else -take
            self.sessions_since_trade = 0
            if resting.remaining:
                resting.status = OrderStatus.PARTIAL
            else:
                self._remove_resting(resting)
                resting.status = OrderStatus.FILLED
        return next_trade_id

    def process_order(
        self,
        order: Order,
        next_trade_id: int,
        day_idx: int,
        slice_idx: int,
    ) -> Tuple[List[Trade], List[Order], int]:
        """Match `order` against resting book.

        Returns: (trades, stp_cancelled_resting_orders, updated_next_trade_id)
        """
        trades: List[Trade] = []
        stp_cancelled: List[Order] = []

        if order.qty <= 0:
            order.status = OrderStatus.REJECTED
            return trades, stp_cancelled, next_trade_id

        # Normalize & check price bounds for non-market orders
        if order.order_type is not OrderType.MARKET:
            p = round_to_tick(order.price, self.spec.tick_size)
            if not self.accepts_price(p, relaxed=order.is_liquidation or order.reduce_only):
                order.status = OrderStatus.REJECTED
                return trades, stp_cancelled, next_trade_id
            order.price = p

        # Post-Only check: reject immediately if it would cross the spread
        if order.order_type is OrderType.POST_ONLY:
            if order.side is Side.BUY:
                ba = self.best_ask()
                if ba is not None and order.price >= ba:
                    order.status = OrderStatus.REJECTED
                    return trades, stp_cancelled, next_trade_id
            else:
                bb = self.best_bid()
                if bb is not None and order.price <= bb:
                    order.status = OrderStatus.REJECTED
                    return trades, stp_cancelled, next_trade_id
            self._add_resting(order)
            return trades, stp_cancelled, next_trade_id

        # Match loop
        while order.remaining > 0:
            if order.side is Side.BUY:
                opp_price = self.best_ask()
                if opp_price is None:
                    break
                if order.order_type is not OrderType.MARKET and opp_price > order.price:
                    break
            else:
                opp_price = self.best_bid()
                if opp_price is None:
                    break
                if order.order_type is not OrderType.MARKET and opp_price < order.price:
                    break
            plan = self.plan_level(order, opp_price, trades)
            next_trade_id = self.commit_level(
                order, plan, next_trade_id, day_idx, slice_idx, trades, stp_cancelled,
            )

        if order.remaining == 0:
            order.status = OrderStatus.FILLED
        elif order.order_type in (OrderType.MARKET, OrderType.IOC):
            order.status = OrderStatus.CANCELLED
            order.remaining = 0
        else:
            self._add_resting(order)

        return trades, stp_cancelled, next_trade_id

    def refresh_mark_price(self) -> int:
        bb = self.best_bid()
        ba = self.best_ask()
        # v4.3 anti-freeze mark rule: if an illiquid/far contract has zero trades today
        # (and stale last_trade from prior sessions) while a valid two-sided book exists,
        # mark cleanly at live two-sided mid (CME/ICE back-month settlement committee convention).
        if self.fast_ema and self.daily_volume == 0 and self.sessions_since_trade >= 1 and bb is not None and ba is not None:
            mid = (bb + ba) // 2
            self.mark_price = max(self.limit_down, min(self.limit_up, round_to_tick(mid, self.spec.tick_size)))
            return self.mark_price
        candidates: List[int] = []
        if self.last_trade is not None:
            candidates.append(self.last_trade)
        if bb is not None and ba is not None:
            candidates.append((bb + ba) // 2)
        elif bb is not None:
            candidates.append(max(bb, self.ema_price))
        elif ba is not None:
            candidates.append(min(ba, self.ema_price))
        candidates.append(self.ema_price)
        candidates.sort()
        med = candidates[len(candidates) // 2]
        self.mark_price = max(self.limit_down, min(self.limit_up, round_to_tick(med, self.spec.tick_size)))
        return self.mark_price

    def compute_settlement_price(self) -> int:
        """Daily settlement price: VWAP if traded, else live two-sided mid / clamped mark price."""
        if self.daily_volume > 0:
            vwap = self.daily_notional // self.daily_volume
            if self.fast_ema:
                # v4: Closing-weighted (90% mark / 10% VWAP) reduces stale intraday smoothing autocorrelation
                raw = (self.mark_price * 9 + vwap) // 10
            else:
                # Blend 70% mark / 30% VWAP to weight closing price while resisting last-tick spoof
                raw = (self.mark_price * 7 + vwap * 3) // 10
        else:
            bb = self.best_bid()
            ba = self.best_ask()
            if self.fast_ema and bb is not None and ba is not None:
                mid = (bb + ba) // 2
                # Gently unstick stale EMA & last_trade toward live two-sided curve when untraded
                self.ema_price = (self.ema_price + mid * 2) // 3
                raw = mid
            else:
                raw = self.mark_price
        return max(self.limit_down, min(self.limit_up, round_to_tick(raw, self.spec.tick_size)))

    def top_levels(self, depth: int = 5) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        bid_prices = sorted((p for p, q in self._bids.items() if q), reverse=True)[:depth]
        ask_prices = sorted(p for p, q in self._asks.items() if q)[:depth]
        bids = [(p, sum(o.remaining for o in self._bids[p])) for p in bid_prices]
        asks = [(p, sum(o.remaining for o in self._asks[p])) for p in ask_prices]
        return bids, asks

    def snapshot(self, slot: str, dte: int) -> OrderBookSnapshot:
        bids, asks = self.top_levels(5)
        return OrderBookSnapshot(
            symbol=self.symbol,
            slot=slot,
            dte=dte,
            best_bid=bids[0][0] if bids else None,
            best_ask=asks[0][0] if asks else None,
            bid_depth=sum(q for _, q in bids),
            ask_depth=sum(q for _, q in asks),
            last_trade=self.last_trade,
            mark_price=self.mark_price,
            prev_settlement=self.prev_settlement,
            limit_down=self.limit_down,
            limit_up=self.limit_up,
            daily_volume=self.daily_volume,
            open_interest=self.open_interest,
            signed_volume=self.signed_volume,
            ema_price=self.ema_price,
            bids=bids,
            asks=asks,
        )
