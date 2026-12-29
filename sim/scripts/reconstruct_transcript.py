"""Reconstruct full-prompt decisions_transcript.jsonl from deduplicated llm_trajectory.jsonl.gz + shared system prompt.

Example:
  python scripts/reconstruct_transcript.py --trajectory ../experiments/v4_3/baseline_dfb/llm_trajectory.jsonl.gz --out baseline_full_transcript.jsonl
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser(description="Reconstruct full decisions_transcript.jsonl from archived trajectory.")
    p.add_argument("--trajectory", required=True, help="Path to llm_trajectory.jsonl.gz")
    p.add_argument("--system-prompt", default=None, help="Path to shared system_prompt_*.txt (auto-detected if omitted)")
    p.add_argument("--out", required=True, help="Output .jsonl path")
    args = p.parse_args()

    traj_p = Path(args.trajectory)
    if args.system_prompt:
        sys_p = Path(args.system_prompt)
    else:
        parent = traj_p.parent.parent
        cands = list(parent.glob("system_prompt*.txt"))
        if not cands:
            raise FileNotFoundError(f"Could not auto-detect system_prompt*.txt in {parent}")
        sys_p = cands[0]

    sys_txt = sys_p.read_text(encoding="utf-8")
    out_p = Path(args.out)
    n = 0
    with gzip.open(traj_p, "rt", encoding="utf-8") as fin, out_p.open("w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            rec["system_prompt"] = sys_txt
            rec["prompt"] = f"{sys_txt}\n\n{rec.get('prefix_user', '')}\n\n{rec.get('suffix_user', '')}"
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"Reconstructed {n:,} full-prompt LLM wakeups -> {out_p}")

if __name__ == "__main__":
    main()
