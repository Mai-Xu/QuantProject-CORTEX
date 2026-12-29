"""Execution invariants: cash conservation alone cannot catch an orphan leg."""

import unittest

from cortex_sim.calendar import TradingCalendar
from cortex_sim.exchange import Exchange, ExchangeConfig
from cortex_sim.types import OrderStatus, OrderType, Side, usd_to_micro as u


PAIR = "M1-M2"
BUY, SELL = Side.BUY, Side.SELL
IOC, LIMIT, POST = OrderType.IOC, OrderType.LIMIT, OrderType.POST_ONLY


class TestAtomicSpreads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calendar = TradingCalendar()

    def market(self, cash=50_000, day=0, prices=(3, 3)):
        ex = Exchange(self.calendar, ExchangeConfig(enable_native_spreads=True))
        ex.day_idx = day
        syms = self.calendar.active_symbols(day)
        for sym, p in zip(syms, prices):
            ex.list_contract(self.calendar.contracts[sym], u(p))
        ex.sync_spread_books(day)
        for aid in ("B", "C", "D"):
            ex.register_account(aid, 1_000_000)
        ex.register_account("A", cash)
        self.addCleanup(ex.assert_conservation, "post-test")
        return ex, syms[0], syms[1]

    def test_archived_lab_roll_day_850_has_no_naked_leg(self):
        # Reconstructed from the original 2026-04-06 session, slice 1. The
        # 9-lot sale was previously counted as a roll despite buying zero M2.
        ex, n, f = self.market(12_853.3885, day=850, prices=(1.85, 2.48, 1.92))
        q = self.calendar.active_symbols(850)[2]
        for symbol, qty in ((n, 9), (f, 17), (q, 14)):
            mark = ex.books[symbol].mark_price
            ex._apply_fill("A", symbol, BUY, mark, qty)
            ex._apply_fill("D", symbol, SELL, mark, qty)
            ex._recompute_open_interest(symbol)
        self.assertEqual(ex.position_margins("A"), (u(13_686), u(7_354.7)))
        near, _ = ex.submit_order("B", n, BUY, 10, LIMIT, u(1.80))
        far, _ = ex.submit_order("C", f, SELL, 10, LIMIT, u(2.35))
        _, claimed = ex.submit_spread_order("A", PAIR, SELL, 9, IOC, u(-0.61))
        self.assertEqual(claimed, 0)
        self.assertEqual((ex.accounts["A"].qty(n), ex.accounts["A"].qty(f)), (9, 17))
        self.assertEqual((near.remaining, far.remaining), (10, 10))
        self.assertEqual((ex.total_spread_volume, ex.implied_spread_volume), (0, 0))
        self.assertEqual(ex.equity("A"), u(12_853.3885))
        # Same quotes with sufficient funding: both legs now have to trade.
        ex.deposit("A", u(5_000))
        order, done = ex.submit_spread_order("A", PAIR, SELL, 9, IOC, u(-0.61))
        self.assertEqual((done, order.status), (9, OrderStatus.FILLED))
        self.assertEqual((ex.accounts["A"].qty(n), ex.accounts["A"].qty(f)), (0, 26))
        self.assertEqual((near.remaining, far.remaining), (1, 1))

    def test_combined_margin_both_directions_and_fees(self):
        for side, sign in ((BUY, 1), (SELL, -1)):
            with self.subTest(side=side):
                ex, n, f = self.market(500)
                ex.submit_order("B", n, SELL if sign > 0 else BUY, 1, POST, u(3))
                ex.submit_order("C", f, side, 1, POST, u(3))
                o, done = ex.submit_spread_order("A", PAIR, side, 1, IOC, 0)
                self.assertEqual((o.status, done), (OrderStatus.FILLED, 1))
                self.assertEqual((ex.accounts["A"].qty(n), ex.accounts["A"].qty(f)), (sign, -sign))
                self.assertEqual(ex.accounts["A"].fees_paid, u(1.2))
                self.assertEqual(ex.available_margin("A"), u(138.8))
                self.assertEqual(ex.spread_books[PAIR].daily_volume, 1)
                self.assertEqual(ex.implied_spread_volume, 1)

    def test_implied_respects_far_collar_without_mutating_near_or_self_quote(self):
        ex, n, f = self.market()
        own, _ = ex.submit_order("A", n, SELL, 1, POST, u(3))
        near, _ = ex.submit_order("B", n, SELL, 2, POST, u(3))
        far, _ = ex.submit_order("C", f, BUY, 2, POST, u(3))
        ex.books[f].mark_price = u(2.75)
        _, done = ex.submit_spread_order("A", PAIR, BUY, 2, OrderType.MARKET)
        self.assertEqual(done, 0)
        self.assertEqual((own.remaining, near.remaining, far.remaining), (1, 2, 2))
        self.assertEqual(ex.accounts["A"].total_abs_qty(), 0)
        self.assertEqual(ex._next_trade_id, 1)

    def test_mixed_native_and_implied_partial_depth_fifo_and_stp(self):
        ex, n, f = self.market()
        ex.submit_spread_order("B", PAIR, SELL, 2, LIMIT, u(-0.01))
        own, _ = ex.submit_order("A", n, SELL, 1, POST, u(3))
        m1, _ = ex.submit_order("B", n, SELL, 2, POST, u(3))
        m2, _ = ex.submit_order("D", n, SELL, 4, POST, u(3))
        ex.submit_order("C", f, BUY, 3, POST, u(3))
        o, done = ex.submit_spread_order("A", PAIR, BUY, 7, IOC, 0)
        self.assertEqual((done, o.status, o.remaining), (5, OrderStatus.CANCELLED, 0))
        self.assertEqual((ex.accounts["A"].qty(n), ex.accounts["A"].qty(f)), (5, -5))
        self.assertEqual((m1.remaining, m2.remaining), (0, 3))
        self.assertEqual(own.status, OrderStatus.CANCELLED)
        self.assertEqual((ex.total_spread_volume, ex.implied_spread_volume), (5, 3))
        self.assertEqual((ex.books[n].daily_volume, ex.books[f].daily_volume), (5, 5))

    def test_spread_limit_is_respected_even_at_price_bands(self):
        ex, n, f = self.market()
        for price in (1.0, -1.0):
            _, filled = ex.submit_spread_order("B", PAIR, SELL, 1, POST, u(price))
            self.assertEqual(filled, 0)
            self.assertFalse(ex.spread_books[PAIR].orders)
        ex.submit_spread_order("B", PAIR, SELL, 1, POST, u(0.72))
        _, done = ex.submit_spread_order("A", PAIR, BUY, 1, OrderType.MARKET)
        self.assertEqual(done, 1)
        self.assertEqual(ex.books[n].last_trade - ex.books[f].last_trade, u(0.72))
        self.assertEqual(ex.books[n].last_trade, ex.books[n].limit_up)
        self.assertEqual(ex.books[f].last_trade, ex.books[f].limit_down)
        self.assertEqual((ex.accounts["A"].qty(n), ex.accounts["A"].qty(f)), (1, -1))

    def test_spread_reservation_partial_cancel_expiry_and_stale_maker(self):
        ex, n, f = self.market(800)
        first, _ = ex.submit_spread_order("A", PAIR, BUY, 2, POST, 0)
        extra, _ = ex.submit_spread_order("A", PAIR, BUY, 1, POST, 0)
        self.assertEqual(extra.status, OrderStatus.REJECTED)
        self.assertEqual(ex.withdraw("A", u(1_000)), u(80))
        self.assertEqual(ex.frozen_order_margin("A"), u(720))
        ex.submit_spread_order("B", PAIR, SELL, 1, IOC, 0)
        self.assertEqual(first.remaining, 1)
        self.assertEqual(ex.frozen_order_margin("A"), u(360))
        ex.cancel_spread_for_agent_pair("A", PAIR)
        self.assertEqual(ex.frozen_order_margin("A"), 0)
        ex.submit_spread_order("A", PAIR, BUY, 1, POST, 0)
        ex.books[n].mark_price = u(2.80)
        _, done = ex.submit_spread_order("B", PAIR, SELL, 1, IOC, 0)
        self.assertEqual(done, 0)
        self.assertEqual(ex.frozen_order_margin("A"), 0)
        ex.submit_spread_order("C", PAIR, BUY, 1, POST, 0)
        self.assertGreater(ex.frozen_order_margin("C"), 0)
        ex.settle_expiring_contract(n, u(3))
        self.assertEqual(ex.frozen_order_margin("C"), 0)

    def test_close_one_near_does_not_authorize_twenty_new_far_lots(self):
        ex, n, f = self.market(500)
        ex.submit_order("B", n, SELL, 1, LIMIT, u(3))
        ex.submit_order("A", n, BUY, 1, IOC, u(3))
        ex.submit_spread_order("C", PAIR, BUY, 20, POST, 0)
        _, done = ex.submit_spread_order("A", PAIR, SELL, 20, IOC, 0)
        self.assertEqual(done, 0)
        self.assertEqual((ex.accounts["A"].qty(n), ex.accounts["A"].qty(f)), (1, 0))

    def test_reduce_only_cannot_flip_across_levels_or_after_another_fill(self):
        ex, n, _ = self.market()
        ex.submit_order("B", n, SELL, 4, LIMIT, u(3))
        ex.submit_order("A", n, BUY, 4, IOC, u(3))
        ex.submit_order("A", n, SELL, 2, LIMIT, u(3.01))
        ex.submit_order("A", n, SELL, 3, LIMIT, u(3.02), reduce_only=True)
        ex.submit_order("A", n, SELL, 3, LIMIT, u(3.03), reduce_only=True)
        _, trades = ex.submit_order("C", n, BUY, 9, IOC, u(3.10))
        self.assertEqual(sum(t.qty for t in trades), 4)
        self.assertEqual(ex.accounts["A"].qty(n), 0)
        self.assertFalse(ex.books[n].agent_orders["A"])

    def test_spread_fill_cancels_stale_outright_exit(self):
        ex, n, _ = self.market()
        ex.submit_order("B", n, SELL, 1, LIMIT, u(3))
        ex.submit_order("A", n, BUY, 1, IOC, u(3))
        close, _ = ex.submit_order("A", n, SELL, 1, POST, u(3.1), reduce_only=True)
        ex.submit_spread_order("B", PAIR, BUY, 1, LIMIT, 0)
        ex.submit_spread_order("A", PAIR, SELL, 1, IOC, 0)
        self.assertEqual(close.status, OrderStatus.CANCELLED)
        self.assertEqual(ex.accounts["A"].qty(n), 0)
