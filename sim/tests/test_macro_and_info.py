import unittest

from cortex_sim.calendar import TradingCalendar
from cortex_sim.macro.events import build_event_catalog
from cortex_sim.macro.info_bus import InfoBus
from cortex_sim.macro.world import PhysicalWorld
from cortex_sim.types import AgentRole


class TestMacroAndInfo(unittest.TestCase):
    def test_rumors_have_zero_physical_impact(self):
        cal = TradingCalendar()
        w1 = PhysicalWorld(build_event_catalog(cal, "baseline"), seed=99)
        w2 = PhysicalWorld(build_event_catalog(cal, "no_rumors"), seed=99)
        for d in range(cal.num_days):
            s1 = w1.step(d)
            s2 = w2.step(d)
            self.assertAlmostEqual(s1.spot_true, s2.spot_true, places=12)

    def test_info_bus_strict_causality_and_asymmetry(self):
        cal = TradingCalendar()
        evs = build_event_catalog(cal, "baseline")
        ev_map = {e.event_id: e for e in evs}
        bus = InfoBus(cal, evs, seed=42, symmetric=False)
        bus.register_agent("NC", AgentRole.NEOCLOUD)
        bus.register_agent("LAB", AgentRole.AI_LAB)
        bus.register_agent("MACRO", AgentRole.MACRO_FUND)
        for i in range(15):
            bus.register_agent(f"R{i}", AgentRole.RETAIL)

        for d, items in bus._schedule.items():
            for aid, pe in items:
                orig = ev_map[pe.event_id]
                # Never delivered before event actually occurs!
                self.assertGreaterEqual(d, orig.occur_day, f"Causal violation for {aid} on {pe.event_id}")
                self.assertEqual(pe.is_early_signal, d < orig.public_day)

        delays = bus.avg_delay_by_role()
        # Supply-side & macro must be strictly faster than retail on average
        self.assertLess(delays["NEOCLOUD"], delays["RETAIL"])
        self.assertLess(delays["MACRO_FUND"], delays["RETAIL"])
        self.assertLess(delays["AI_LAB"], delays["RETAIL"])

    def test_symmetric_mode_zero_delay_and_no_rumors(self):
        cal = TradingCalendar()
        evs = build_event_catalog(cal, "baseline")
        bus = InfoBus(cal, evs, seed=42, symmetric=True)
        bus.register_agent("NC", AgentRole.NEOCLOUD)
        bus.register_agent("R1", AgentRole.RETAIL)
        for _, _, delay, is_rumor in bus.lead_lag_records:
            self.assertEqual(delay, 0)
            self.assertFalse(is_rumor)


if __name__ == "__main__":
    unittest.main()
