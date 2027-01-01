"""Zero-Cost Bit-for-Bit Replay Verifier for Archived CORTEX v4.3 Runs ($0 API Cost).

Example:
  python scripts/replay_archived_run.py --arm baseline_dfb
  python scripts/replay_archived_run.py --arm manip_cortex_gov
  python scripts/replay_archived_run.py --all
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from cortex_sim.agents.oracle import ReplayOracle
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.validation import audit_result

ARMS = (
    "baseline_dfb", "nodfb", "term_dense_monthly",
    "warehouse_im_only", "warehouse_im_plus_vm_repo", "warehouse_loose",
    "cot_realtime", "cot_opaque",
    "multigen_split", "multigen_naive",
    "manip_weak_gov", "manip_cortex_gov",
)

def replay_one(arm: str, exp_root: Path) -> bool:
    arm_dir = exp_root / arm
    dec_gz = arm_dir / "decisions.json.gz"
    daily_csv = arm_dir / "daily.csv"
    if not dec_gz.exists() or not daily_csv.exists():
        print(f"[SKIP] {arm}: missing archived files in {arm_dir}")
        return False
    with gzip.open(dec_gz, "rt", encoding="utf-8") as f:
        decs = json.load(f)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(decs, tmp, ensure_ascii=False)
        tmp_path = Path(tmp.name)
    try:
        oracle = ReplayOracle(decisions_path=tmp_path, strict=True)
        cfg = SimulationConfig.v4_3_preset(arm=arm, seed=42, scenario="baseline", oracle=oracle, record_decisions=False)
        res = SimulationEngine(cfg).run()
        oracle.assert_complete()
        audit = audit_result(res)
        ref = pd.read_csv(daily_csv)
        max_spot_diff = float((res.daily_df["spot_true"] - ref["spot_true"]).abs().max())
        max_m1_diff = float((res.daily_df["M1_price"] - ref["M1_price"]).abs().max())
        cons_err = int(res.max_abs_conservation_err)
        ok = (
            all(audit.values())
            and max_spot_diff < 1e-9
            and max_m1_diff < 1e-9
            and cons_err == 0
        )
        status = "PASS" if ok else "DIFF"
        print(
            f"[{status}] {arm:26s} | hits={oracle.hits} misses={oracle.misses} | trades={res.total_trades:7,} "
            f"| max_spot_diff={max_spot_diff:.2e} | max_m1_diff={max_m1_diff:.2e} "
            f"| cons_err={cons_err}"
        )
        return ok
    finally:
        tmp_path.unlink(missing_ok=True)

def main() -> None:
    p = argparse.ArgumentParser(description="Bit-for-bit offline ReplayOracle verifier on archived v4.3 arms.")
    p.add_argument("--arm", choices=ARMS, default="baseline_dfb")
    p.add_argument("--all", action="store_true", help="Replay all 12 archived v4.3 arms")
    p.add_argument("--experiments-dir", default=str(REPO / "experiments" / "v4_3"))
    args = p.parse_args()
    exp_root = Path(args.experiments_dir)
    targets = ARMS if args.all else (args.arm,)
    results = [replay_one(a, exp_root) for a in targets]
    if not all(results):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
