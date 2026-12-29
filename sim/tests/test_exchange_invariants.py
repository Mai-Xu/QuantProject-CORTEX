import unittest
import numpy as np

from cortex_sim.calendar import TradingCalendar
from cortex_sim.exchange import Exchange, ExchangeConfig
from cortex_sim.types import OrderType, Side, usd_to_micro


class TestExchangeInvariants(unittest.TestCase):
    def test_fill_flip_mtm_expiry_conservation(self):
        cal = TradingCalendar()
        ex = Exchange(cal, ExchangeConfig(init_insurance_fund_usd=100_000.0))
        ex.register_account("A", 50_000.0)
        ex.register_account("B", 50_000.0)
        ex.register_account("C", 50_000.0)
        sym = cal.active_symbols(0)[0]
        ex.list_contract(cal.contracts[sym], usd_to_micro(3.00))

        # A buys 10 from B at 3.01
        ex.submit_order("B", sym, Side.SELL, 10, OrderType.LIMIT, usd_to_micro(3.01))
        ex.submit_order("A", sym, Side.BUY, 10, OrderType.LIMIT, usd_to_micro(3.01))
        ex.assert_conservation("after open")
        self.assertEqual(ex.books[sym].open_interest, 10)

        # A flips long 10 -> short 5 against C at 3.07 (tests sign-flipping & odd division)
        ex.submit_order("C", sym, Side.BUY, 15, OrderType.LIMIT, usd_to_micro(3.07))
        ex.submit_order("A", sym, Side.SELL, 15, OrderType.LIMIT, usd_to_micro(3.07))
        ex.assert_conservation("after flip")
        self.assertEqual(ex.accounts["A"].qty(sym), -5)
        self.assertEqual(ex.accounts["B"].qty(sym), -10)
        self.assertEqual(ex.accounts["C"].qty(sym), 15)

        # Daily MTM
        ex.end_of_day_mtm()
        ex.assert_conservation("after mtm")

        # Deposit / withdraw
        ex.deposit("B", usd_to_micro(12_345.67))
        ex.withdraw("C", usd_to_micro(5_000.0))
        ex.assert_conservation("after deposit/withdraw")

        # Expiry cash settlement with jump
        ex.settle_expiring_contract(sym, usd_to_micro(3.45))
        ex.assert_conservation("after expiry")
        self.assertEqual(sum(acc.total_abs_qty() for acc in ex.accounts.values()), 0)

    def test_liquidation_insurance_fund_and_adl_exact_conservation(self):
        cal = TradingCalendar()
        # Tiny insurance fund so ADL haircut MUST activate!
        ex = Exchange(cal, ExchangeConfig(init_insurance_fund_usd=500.0))
        ex.register_account("SHORT_POOR", 6_000.0)
        ex.register_account("LONG_RICH", 200_000.0)
        sym = cal.active_symbols(0)[0]
        ex.list_contract(cal.contracts[sym], usd_to_micro(3.00))

        # Open 10 contracts ($30k notional, IM=$4.5k if base or $6k if near) -> open 8 contracts
        ex.submit_order("LONG_RICH", sym, Side.BUY, 8, OrderType.LIMIT, usd_to_micro(3.00))
        ex.submit_order("SHORT_POOR", sym, Side.SELL, 8, OrderType.LIMIT, usd_to_micro(3.00))
        ex.assert_conservation("before crash")

        # Simulate massive gap up with EMPTY book -> forces ADL takeover + IF drain + ADL haircut!
        ex.books[sym].mark_price = usd_to_micro(4.50)  # +$1.50 * 8 * 1000 = $12,000 loss on $6,000 equity!
        ex.books[sym].ema_price = usd_to_micro(4.50)
        ex.books[sym].last_trade = usd_to_micro(4.50)
        ex.books[sym].limit_up = usd_to_micro(5.00)
        evs = ex.check_liquidations()
        self.assertGreater(len(evs), 0)
        self.assertEqual(ex.insurance_fund, 0)
        self.assertGreater(ex.accounts["LONG_RICH"].adl_haircut_paid, 0)
        self.assertTrue(ex.accounts["SHORT_POOR"].is_bankrupt)
        self.assertEqual(ex.accounts["SHORT_POOR"].total_abs_qty(), 0)
        self.assertEqual(ex.equity("SHORT_POOR"), 0)
        ex.assert_conservation("after ADL takeover + haircut")

    def test_cross_month_spread_margin_discount(self):
        cal = TradingCalendar()
        ex = Exchange(cal)
        ex.register_account("SPREADER", 100_000.0)
        ex.register_account("MM", 1_000_000.0)
        m1, m2 = cal.active_symbols(0)[0], cal.active_symbols(0)[1]
        ex.list_contract(cal.contracts[m1], usd_to_micro(3.00))
        ex.list_contract(cal.contracts[m2], usd_to_micro(3.00))

        ex.submit_order("MM", m1, Side.SELL, 10, OrderType.LIMIT, usd_to_micro(3.00))
        ex.submit_order("SPREADER", m1, Side.BUY, 10, OrderType.LIMIT, usd_to_micro(3.00))
        im_one, _ = ex.position_margins("SPREADER")

        ex.submit_order("MM", m2, Side.BUY, 10, OrderType.LIMIT, usd_to_micro(3.00))
        ex.submit_order("SPREADER", m2, Side.SELL, 10, OrderType.LIMIT, usd_to_micro(3.00))
        im_spread, _ = ex.position_margins("SPREADER")
        # Spread IM should be strictly less than sum of two standalone legs (even less than single leg with 60% discount!)
        self.assertLess(im_spread, im_one)
        ex.assert_conservation("after spread")

    def test_random_fuzz_5000_orders(self):
        cal = TradingCalendar()
        ex = Exchange(cal, ExchangeConfig(init_insurance_fund_usd=250_000.0))
        rng = np.random.default_rng(2026)
        agents = [f"A{i}" for i in range(12)]
        for a in agents:
            ex.register_account(a, float(rng.uniform(25_000.0, 150_000.0)))
        syms = cal.active_symbols(5)
        for s in syms:
            ex.list_contract(cal.contracts[s], usd_to_micro(3.00))

        for step in range(5000):
            a = agents[int(rng.integers(0, len(agents)))]
            s = syms[int(rng.integers(0, len(syms)))]
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            ot = [OrderType.LIMIT, OrderType.IOC, OrderType.POST_ONLY, OrderType.MARKET][int(rng.integers(0, 4))]
            mid = ex.books[s].mark_price / 1_000_000.0
            p = usd_to_micro(mid + float(rng.normal(0.0, 0.08)))
            qty = int(rng.integers(1, 15))
            ex.submit_order(a, s, side, qty, ot, price=p)
            if step % 100 == 0:
                ex.check_liquidations()
                ex.assert_conservation(f"fuzz step {step}")
            if step % 500 == 0:
                ex.end_of_day_mtm()
                ex.assert_conservation(f"fuzz mtm {step}")
        ex.assert_conservation("fuzz end")


if __name__ == "__main__":
    unittest.main()
