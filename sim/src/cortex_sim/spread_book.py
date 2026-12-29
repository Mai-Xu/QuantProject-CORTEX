"""Exact fixed-point Native Calendar Spread Order Book (price = near_leg - far_leg in micro-USD)."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .types import (
    OrderStatus,
    OrderType,
    Side,
    SpreadBookSnapshot,
    TICK_SIZE,
    round_to_tick,
)


@dataclass
class SpreadOrder:
    order_id: int
    agent_id: str
    pair_id: str
    side: Side              # BUY = buy near / sell far; SELL = sell near / buy far
    order_type: OrderType
    price: int              # signed spread price = near_price - far_price (micro-USD)
    qty: int
    remaining: int
    timestamp: int
    status: OrderStatus = OrderStatus.NEW
    reserve_micro: int = 0  # reservation for original qty, released pro rata

    def frozen(self, release: int = 0) -> int:
        remaining = max(0, self.remaining - release)
        return (remaining * self.reserve_micro + self.qty - 1) // self.qty if self.qty > 0 else 0


@dataclass(frozen=True)
class SpreadFill:
    pair_id: str
    spread_price: int       # near - far (micro-USD)
    qty: int
    buyer_id: str           # buys near, sells far
    seller_id: str          # sells near, buys far
    aggressor_side: Side
    maker_order_id: int
    taker_order_id: int
    is_implied: bool = False


class CalendarSpreadBook:
    """Native calendar spread LOB with strict price-time priority and signed micro-USD spread ticks."""

    def __init__(self, pair_id: str, near_slot: str, far_slot: str, near_symbol: str, far_symbol: str) -> None:
        self.pair_id = pair_id
        self.near_slot = near_slot
        self.far_slot = far_slot
        self.near_symbol = near_symbol
        self.far_symbol = far_symbol
        self._bids: Dict[int, Deque[SpreadOrder]] = {}
        self._asks: Dict[int, Deque[SpreadOrder]] = {}
        self._bid_heap: List[int] = []   # max-heap via negated price
        self._ask_heap: List[int] = []   # min-heap
        self.orders: Dict[int, SpreadOrder] = {}
        self.agent_orders: Dict[str, set[int]] = {}
        self.daily_volume: int = 0

    def reset_for_symbols(self, near_symbol: str, far_symbol: str) -> None:
        if self.near_symbol != near_symbol or self.far_symbol != far_symbol:
            self.clear_all()
            self.near_symbol = near_symbol
            self.far_symbol = far_symbol

    def reset_daily_stats(self) -> None:
        self.daily_volume = 0

    def _clean_bid_heap(self) -> None:
        while self._bid_heap:
            p = -self._bid_heap[0]
            if not self._bids.get(p):
                heapq.heappop(self._bid_heap)
                self._bids.pop(p, None)
            else:
                break

    def _clean_ask_heap(self) -> None:
        while self._ask_heap:
            p = self._ask_heap[0]
            if not self._asks.get(p):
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

    def _add_resting(self, order: SpreadOrder) -> None:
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

    def _remove_resting(self, order: SpreadOrder) -> None:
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

    def cancel(self, order_id: int) -> Optional[SpreadOrder]:
        order = self.orders.get(order_id)
        if order is None:
            return None
        self._remove_resting(order)
        order.status = OrderStatus.CANCELLED
        order.remaining = 0
        return order

    def cancel_agent_orders(self, agent_id: str) -> List[SpreadOrder]:
        ids = list(self.agent_orders.get(agent_id, ()))
        return [o for oid in ids if (o := self.cancel(oid)) is not None]

    def clear_all(self) -> None:
        for oid in list(self.orders.keys()):
            self.cancel(oid)

    def process_order(
        self,
        order: SpreadOrder,
        settle: Optional[Callable[[SpreadFill, SpreadOrder], Optional[int]]] = None,
    ) -> List[SpreadFill]:
        """Match FIFO. A settlement callback can reject a maker or taker by ID
        before either order or the tape records a fill.
        """
        fills: List[SpreadFill] = []
        if order.qty <= 0:
            order.status = OrderStatus.REJECTED
            return fills
        if order.order_type is not OrderType.MARKET:
            order.price = round_to_tick(order.price, TICK_SIZE)

        if order.order_type is OrderType.POST_ONLY:
            if order.side is Side.BUY:
                ba = self.best_ask()
                if ba is not None and order.price >= ba:
                    order.status = OrderStatus.REJECTED
                    return fills
            else:
                bb = self.best_bid()
                if bb is not None and order.price <= bb:
                    order.status = OrderStatus.REJECTED
                    return fills
            self._add_resting(order)
            return fills

        while order.remaining > 0:
            if order.side is Side.BUY:
                opp_price = self.best_ask()
                if opp_price is None:
                    break
                if order.order_type is not OrderType.MARKET and opp_price > order.price:
                    break
                level_q = self._asks[opp_price]
                opp_book = self._asks
            else:
                opp_price = self.best_bid()
                if opp_price is None:
                    break
                if order.order_type is not OrderType.MARKET and opp_price < order.price:
                    break
                level_q = self._bids[opp_price]
                opp_book = self._bids

            while order.remaining > 0 and level_q:
                resting = level_q[0]
                if resting.agent_id == order.agent_id:
                    level_q.popleft()
                    self.orders.pop(resting.order_id, None)
                    aset = self.agent_orders.get(resting.agent_id)
                    if aset is not None:
                        aset.discard(resting.order_id)
                    resting.status = OrderStatus.CANCELLED
                    resting.remaining = 0
                    continue

                fill_qty = min(order.remaining, resting.remaining)
                buyer_id = order.agent_id if order.side is Side.BUY else resting.agent_id
                seller_id = resting.agent_id if order.side is Side.BUY else order.agent_id
                fill = SpreadFill(
                    pair_id=self.pair_id,
                    spread_price=opp_price,
                    qty=fill_qty,
                    buyer_id=buyer_id,
                    seller_id=seller_id,
                    aggressor_side=order.side,
                    maker_order_id=resting.order_id,
                    taker_order_id=order.order_id,
                )
                if settle is not None:
                    rejected = settle(fill, resting)
                    if rejected == resting.order_id:
                        self.cancel(resting.order_id)
                        continue
                    if rejected == order.order_id:
                        order.status = OrderStatus.CANCELLED if fills else OrderStatus.REJECTED
                        order.remaining = 0
                        return fills
                order.remaining -= fill_qty
                resting.remaining -= fill_qty
                fills.append(fill)
                self.daily_volume += fill_qty
                if resting.remaining == 0:
                    level_q.popleft()
                    self.orders.pop(resting.order_id, None)
                    aset = self.agent_orders.get(resting.agent_id)
                    if aset is not None:
                        aset.discard(resting.order_id)
                    resting.status = OrderStatus.FILLED
                else:
                    resting.status = OrderStatus.PARTIAL

            if not level_q:
                opp_book.pop(opp_price, None)

        if order.remaining == 0:
            order.status = OrderStatus.FILLED
        elif order.order_type in (OrderType.MARKET, OrderType.IOC):
            order.status = OrderStatus.CANCELLED
            order.remaining = 0
        else:
            self._add_resting(order)
        return fills

    def snapshot(
        self,
        near_mark: int,
        far_mark: int,
        implied_bid: Optional[int],
        implied_ask: Optional[int],
    ) -> SpreadBookSnapshot:
        bb = self.best_bid()
        ba = self.best_ask()
        bid_depth = sum(o.remaining for q in self._bids.values() for o in q)
        ask_depth = sum(o.remaining for q in self._asks.values() for o in q)
        return SpreadBookSnapshot(
            pair_id=self.pair_id,
            near_slot=self.near_slot,
            far_slot=self.far_slot,
            near_symbol=self.near_symbol,
            far_symbol=self.far_symbol,
            best_bid=bb,
            best_ask=ba,
            implied_bid=implied_bid,
            implied_ask=implied_ask,
            mark_spread=near_mark - far_mark,
            bid_depth=bid_depth,
            ask_depth=ask_depth,
            daily_volume=self.daily_volume,
        )
