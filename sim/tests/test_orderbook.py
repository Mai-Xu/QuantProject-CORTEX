import unittest

from cortex_sim.orderbook import LimitOrderBook
from cortex_sim.types import ContractSpec, Order, OrderStatus, OrderType, Side, usd_to_micro


class TestOrderBook(unittest.TestCase):
    def setUp(self):
        self.spec = ContractSpec("CX2401", 2024, 1, 0, 20, False)
        self.book = LimitOrderBook(self.spec, usd_to_micro(3.00), daily_limit_pct=0.12, collar_pct=0.08)

    def test_price_time_priority(self):
        o1 = Order(1, "A", "CX2401", Side.SELL, OrderType.LIMIT, usd_to_micro(3.05), 10, 10, 1)
        o2 = Order(2, "B", "CX2401", Side.SELL, OrderType.LIMIT, usd_to_micro(3.05), 10, 10, 2)
        o3 = Order(3, "C", "CX2401", Side.SELL, OrderType.LIMIT, usd_to_micro(3.02), 5, 5, 3)
        tid = 1
        for o in (o1, o2, o3):
            _, _, tid = self.book.process_order(o, tid, 0, 0)
        buy = Order(4, "D", "CX2401", Side.BUY, OrderType.LIMIT, usd_to_micro(3.05), 12, 12, 4)
        trades, _, tid = self.book.process_order(buy, tid, 0, 0)
        # Must fill C@3.02 (5), then A@3.05 (7) before B@3.05
        self.assertEqual([(t.seller_id, t.qty, t.price) for t in trades], [
            ("C", 5, usd_to_micro(3.02)),
            ("A", 7, usd_to_micro(3.05)),
        ])
        self.assertEqual(o1.remaining, 3)
        self.assertEqual(o2.remaining, 10)

    def test_post_only_and_ioc_and_stp(self):
        ask = Order(1, "A", "CX2401", Side.SELL, OrderType.LIMIT, usd_to_micro(3.05), 10, 10, 1)
        _, _, tid = self.book.process_order(ask, 1, 0, 0)

        # Post-only crossing spread must be rejected
        po = Order(2, "B", "CX2401", Side.BUY, OrderType.POST_ONLY, usd_to_micro(3.05), 5, 5, 2)
        trs, _, tid = self.book.process_order(po, tid, 0, 0)
        self.assertEqual(trs, [])
        self.assertEqual(po.status, OrderStatus.REJECTED)

        # Self-trade prevention: A buying against A's resting ask cancels resting ask with 0 trades
        stp_buy = Order(3, "A", "CX2401", Side.BUY, OrderType.IOC, usd_to_micro(3.05), 5, 5, 3)
        trs, stp, tid = self.book.process_order(stp_buy, tid, 0, 0)
        self.assertEqual(trs, [])
        self.assertEqual(len(stp), 1)
        self.assertIsNone(self.book.best_ask())

        # Out-of-limit / collar rejected
        fat = Order(4, "B", "CX2401", Side.BUY, OrderType.LIMIT, usd_to_micro(5.00), 1, 1, 4)
        _, _, tid = self.book.process_order(fat, tid, 0, 0)
        self.assertEqual(fat.status, OrderStatus.REJECTED)


if __name__ == "__main__":
    unittest.main()
