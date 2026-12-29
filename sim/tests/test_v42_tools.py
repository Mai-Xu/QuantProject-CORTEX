"""Checks for offline replay manifests and paired experiment reporting."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from quote_size_experiment import METRICS, SCENARIOS, summarize_pairs
from run_v4_offline import _replay_reference


class TestOfflineTools(unittest.TestCase):
    def test_replay_manifest_rejects_changed_file_or_different_run_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            decisions = Path(directory) / "decisions.json"
            decisions.write_bytes(b"[]")
            config = {"seed": 42, "scenario": "baseline"}
            self.assertIsNone(_replay_reference(decisions, config))
            manifest = {"config": config, "passed": True,
                        "sha256": {decisions.name: hashlib.sha256(b"[]").hexdigest()}}
            decisions.with_name("summary.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(_replay_reference(decisions, config), manifest)
            with self.assertRaisesRegex(ValueError, "arguments differ"):
                _replay_reference(decisions, {**config, "seed": 77})
            decisions.write_bytes(b"[{}]")
            with self.assertRaisesRegex(ValueError, "does not match"):
                _replay_reference(decisions, config)

    def test_comparisons_are_paired_within_seed(self):
        rows = []
        seeds = [11, 42, 77]
        for scenario in SCENARIOS:
            for seed, base, larger in zip(seeds, [50, 5, 25], [12, 18, 30]):
                for scale, value in ((1.0, base), (1.5, larger)):
                    rows.append(dict(scenario=scenario, seed=seed, size_multiplier=scale,
                                     **{metric: value for metric in METRICS}))
        summary = summarize_pairs(list(reversed(rows)), seeds)
        # Median of (-38, +13, +5) is +5. Difference between medians is -7.
        for scenario in SCENARIOS:
            self.assertEqual(summary[scenario]["missing_close_days"], {
                "control_median": 25, "larger_median": 18, "median_paired_change": 5,
                "pairs_lower": 1, "pairs_higher": 2,
            })
        with self.assertRaisesRegex(ValueError, "complete pair"):
            summarize_pairs(rows[:-1], seeds)
        with self.assertRaisesRegex(ValueError, "complete pair"):
            summarize_pairs(rows[:-1] + [rows[0]], seeds)

