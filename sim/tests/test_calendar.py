import datetime as dt
import unittest

from cortex_sim.calendar import TradingCalendar, five_contract_months, make_symbol, third_friday


class TestCalendar(unittest.TestCase):
    def test_five_contract_rule_matches_proposal(self):
        # Proposal example: 2612 -> 2612, 2701, 2703, 2706, 2709
        syms = [make_symbol(y, m) for y, m in five_contract_months(2026, 12)]
        self.assertEqual(syms, ["CX2612", "CX2701", "CX2703", "CX2706", "CX2709"])

        # When M2 is a quarterly month (e.g. 2702 -> M1=2702, M2=2703), next 3 quarters are 2706, 2709, 2712
        syms2 = [make_symbol(y, m) for y, m in five_contract_months(2027, 2)]
        self.assertEqual(syms2, ["CX2702", "CX2703", "CX2706", "CX2709", "CX2712"])

        # When M1=2701, M2=2702, next 3 quarters are 2703, 2706, 2709
        syms3 = [make_symbol(y, m) for y, m in five_contract_months(2027, 1)]
        self.assertEqual(syms3, ["CX2701", "CX2702", "CX2703", "CX2706", "CX2709"])

    def test_always_five_distinct_active_contracts(self):
        cal = TradingCalendar()
        self.assertGreater(cal.num_days, 1000)
        for d in range(cal.num_days):
            syms = cal.active_symbols(d)
            self.assertEqual(len(syms), 5)
            self.assertEqual(len(set(syms)), 5)
            # DTE must be strictly increasing from M1 to Q3 and M1 >= 0
            dtes = [cal.dte(s, d) for s in syms]
            self.assertGreaterEqual(dtes[0], 0)
            self.assertEqual(dtes, sorted(dtes))
            self.assertEqual(len(set(dtes)), 5)

    def test_contract_lifetimes_and_third_friday(self):
        cal = TradingCalendar()
        # Non-quarterly contract listed mid-sim: CX2404 (listed when CX2402 expires on 3rd Fri Feb 2024)
        c_nonq = cal.contracts["CX2404"]
        life_nonq = c_nonq.expiry_day_idx - c_nonq.list_day_idx
        self.assertTrue(35 <= life_nonq <= 50, f"Unexpected non-qtr life: {life_nonq}")

        # Quarterly contract listed mid-sim: CX2503 (listed ~Apr 2024, expires Mar 2025 -> ~11 months = ~230 trading days)
        c_q = cal.contracts["CX2503"]
        life_q = c_q.expiry_day_idx - c_q.list_day_idx
        self.assertTrue(215 <= life_q <= 255, f"Unexpected qtr life: {life_q}")

        exp_date = cal.all_dates[c_q.expiry_day_idx]
        self.assertEqual(exp_date, third_friday(2025, 3))
        self.assertEqual(exp_date.weekday(), 4)


if __name__ == "__main__":
    unittest.main()
