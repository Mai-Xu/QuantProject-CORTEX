import unittest

from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.types import participation_ramp_factor


class TestSimulationE2E(unittest.TestCase):
    def test_participation_ramp_linear_from_one_third_to_full(self):
        floor = 1.0 / 3.0
        self.assertAlmostEqual(participation_ramp_factor(0, floor, 252), floor, places=12)
        self.assertAlmostEqual(participation_ramp_factor(126, floor, 252), (floor + 1.0) / 2.0, places=12)
        self.assertEqual(participation_ramp_factor(252, floor, 252), 1.0)
        self.assertEqual(participation_ramp_factor(999, floor, 252), 1.0)
        self.assertEqual(participation_ramp_factor(0, floor, 0), 1.0)

    def test_ramped_world_b_context_carries_maturity_and_conserves(self):
        class Collector:
            def __init__(self):
                self.contexts = []

            def decide(self, ctx):
                self.contexts.append(ctx)
                from cortex_sim.agents.oracle import RuleBasedOracle
                return RuleBasedOracle().decide(ctx)

            def batch_decide(self, contexts):
                self.contexts.extend(contexts)
                from cortex_sim.agents.oracle import RuleBasedOracle
                oracle = RuleBasedOracle()
                return [oracle.decide(ctx) for ctx in contexts]

        collector = Collector()
        cfg = SimulationConfig(
            seed=7,
            slices_per_day=1,
            oracle=collector,
            participation_floor=1.0 / 3.0,
            participation_ramp_days=252,
            label="RampSmoke",
        )
        result = SimulationEngine(cfg).run()
        self.assertEqual(result.max_abs_conservation_err, 0)
        self.assertTrue(collector.contexts)
        self.assertEqual(collector.contexts[0].market_participation_ramp_days, 252)
        self.assertLessEqual(
            collector.contexts[0].market_participation,
            collector.contexts[-1].market_participation,
        )
        self.assertGreaterEqual(collector.contexts[0].market_participation, 1.0 / 3.0)
        self.assertLessEqual(collector.contexts[-1].market_participation, 1.0)
        self.assertAlmostEqual(result.daily_df["participation_factor"].iloc[0], 1.0 / 3.0, places=6)
        self.assertEqual(result.daily_df["participation_factor"].iloc[252], 1.0)

    def test_determinism_and_world_a_b_spot_identity(self):
        cfg_a = SimulationConfig(seed=7, enable_futures=False, slices_per_day=2, label="A")
        cfg_b1 = SimulationConfig(seed=7, enable_futures=True, slices_per_day=2, label="B1")
        cfg_b2 = SimulationConfig(seed=7, enable_futures=True, slices_per_day=2, label="B2")

        res_a = SimulationEngine(cfg_a).run()
        res_b1 = SimulationEngine(cfg_b1).run()
        res_b2 = SimulationEngine(cfg_b2).run()

        self.assertEqual(res_b1.max_abs_conservation_err, 0)
        self.assertEqual(res_b1.total_trades, res_b2.total_trades)
        self.assertTrue((res_b1.daily_df["M1_price"].values == res_b2.daily_df["M1_price"].values).all())
        # Without CapEx feedback, World A and World B share identical true spot path!
        self.assertTrue((res_a.daily_df["spot_true"].values == res_b1.daily_df["spot_true"].values).all())
        self.assertGreater(res_b1.total_trades, 10_000)


if __name__ == "__main__":
    unittest.main()
