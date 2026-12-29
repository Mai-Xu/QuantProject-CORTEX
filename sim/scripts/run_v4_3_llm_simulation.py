"""CORTEX v4.3 Production LLM CLI Runner: supports all controlled institutional arms, generous retries, live mid-run checkpoints & strict gate.

Usage examples:
  # Pilot smoke test (~30 calls via your OpenAI-compatible API in sim/.env):
  python scripts/run_v4_3_llm_simulation.py --arm baseline_dfb --mode pilot --concurrency 4

  # Full 4-year run for ANY controlled institutional arm:
  python scripts/run_v4_3_llm_simulation.py --arm baseline_dfb --mode full --concurrency 4
  python scripts/run_v4_3_llm_simulation.py --arm nodfb --mode full --concurrency 4
  python scripts/run_v4_3_llm_simulation.py --arm warehouse_im_plus_vm_repo --mode full --concurrency 4
  python scripts/run_v4_3_llm_simulation.py --arm cot_realtime --mode full --concurrency 4
  python scripts/run_v4_3_llm_simulation.py --arm term_dense_monthly --mode full --concurrency 4
  python scripts/run_v4_3_llm_simulation.py --arm multigen_split --mode full --concurrency 4
  python scripts/run_v4_3_llm_simulation.py --arm manip_weak_gov --mode full --concurrency 4
  python scripts/run_v4_3_llm_simulation.py --arm manip_cortex_gov --mode full --concurrency 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import os

def _load_dotenv(env_path: Path) -> None:
    """Lightweight zero-dependency .env loader (does not overwrite existing env vars)."""
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ and v:
            os.environ[k] = v

_load_dotenv(ROOT / ".env")


from cortex_sim.agents.oracle import OpenAICompatibleOracle, RuleBasedOracle
from cortex_sim.agents.prompts import PROMPT_VERSION_V4_3, get_system_prompt
from cortex_sim.analytics import compute_stylized_facts, m1_liquidity_diagnostics, role_welfare_table
from cortex_sim.engine import SimulationConfig, SimulationEngine
from cortex_sim.macro.events import SCENARIOS
from cortex_sim.run_logging import JsonlEventLogger
from cortex_sim.validation import audit_result

VALID_ARMS = (
    "baseline_dfb",
    "nodfb",
    "warehouse_im_only",
    "warehouse_im_plus_vm_repo",
    "warehouse_loose",
    "cot_realtime",
    "cot_delayed_10d",
    "cot_opaque",
    "term_dense_monthly",
    "term_classic_5",
    "multigen_split",
    "multigen_naive",
    "manip_weak_gov",
    "manip_cortex_gov",
)

PILOT_DATES = {"2023-08-03", "2024-08-05", "2025-01-27", "2025-12-22", "2026-04-24"}
PILOT_AGENTS = {"NC_LEV_HIGH", "NC_GIANT_LOW", "LAB_FRONTIER", "FUND_MACRO_A", "CTA_TREND_FAST", "PREDATOR_APEX", "KOL_AI_BULL"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


class _SelectivePilotOracle:
    def __init__(self, llm: OpenAICompatibleOracle, dates: set[str], agents: set[str]) -> None:
        self.llm = llm
        self.mask_mode = llm.mask_mode
        self.layout = llm.layout
        self.rationale_lang = llm.rationale_lang
        self.rule = RuleBasedOracle()
        self.dates = dates
        self.agents = agents

    def decide(self, ctx):
        if ctx.date_str in self.dates and ctx.agent_id in self.agents:
            return self.llm.decide(ctx)
        return self.rule.decide(ctx)

    def batch_decide(self, contexts):
        out = [None] * len(contexts)
        llm_idx, llm_ctxs = [], []
        for i, c in enumerate(contexts):
            if c.date_str in self.dates and c.agent_id in self.agents:
                llm_idx.append(i)
                llm_ctxs.append(c)
            else:
                out[i] = self.rule.decide(c)
        if llm_ctxs:
            for i, d in zip(llm_idx, self.llm.batch_decide(llm_ctxs)):
                out[i] = d
        return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run CORTEX v4.3 controlled institutional LLM experiments.")
    p.add_argument("--arm", choices=VALID_ARMS, default="baseline_dfb")
    p.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenario", choices=SCENARIOS, default="baseline")
    p.add_argument("--model", default=os.environ.get("CORTEX_LLM_MODEL", "deepseek-reasoner"))
    p.add_argument("--base-url", default=None)
    p.add_argument("--layout", choices=["shared_day_first", "agent_first"], default="shared_day_first")
    p.add_argument("--cache-mode", choices=["auto", "anthropic", "none"], default="auto")
    p.add_argument("--rationale-lang", choices=["en", "zh"], default="en")
    p.add_argument("--mask-mode", choices=["masked_v4", "masked", "none"], default="masked_v4")
    p.add_argument("--concurrency", type=int, default=9)
    p.add_argument("--max-retries", type=int, default=8)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--max-days", type=int, default=None)
    p.add_argument("--prime-first", action="store_true")
    p.add_argument("--cache-file", default=None)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--save-transcript", action="store_true")
    p.add_argument("--allow-fallbacks", action="store_true")
    args = p.parse_args()

    run_tag = f"v4_3_{args.arm}_s{args.seed}_{args.mode}"
    cache_file = Path(args.cache_file or (ROOT / "v4_3_runtime" / f"llm_cache_{run_tag}.jsonl"))
    oracle = OpenAICompatibleOracle(
        model=args.model,
        base_url=args.base_url,
        cache_path=cache_file,
        cache_only=args.cache_only,
        timeout=args.timeout,
        layout=args.layout,
        cache_mode=args.cache_mode,
        rationale_lang=args.rationale_lang,
        mask_mode=args.mask_mode,
        max_concurrency=args.concurrency,
        max_retries=args.max_retries,
        prime_first=args.prime_first,
    )

    sys_txt = get_system_prompt(oracle.rationale_lang, mask_mode=oracle.mask_mode, prompt_profile="v4.3")
    print(
        f"CORTEX v4.3 Config: arm={args.arm} prompt={PROMPT_VERSION_V4_3} mode={args.mode} model={oracle.model} "
        f"mask={oracle.mask_mode} conc={oracle.max_concurrency} retries={oracle.max_retries} "
        f"timeout={oracle.timeout:.0f}s cached={len(oracle._cache)} sys_chars={len(sys_txt):,}",
        flush=True,
    )
    if args.dry_run:
        return
    if not args.cache_only and not oracle.api_key:
        p.error("No LLM API key found! Copy sim/.env.example to sim/.env and set CORTEX_LLM_API_KEY (or DEEPSEEK_API_KEY / OPENAI_API_KEY), or pass --cache-only to replay an archived cache.")

    started_utc = _utc_now()
    log_dir = Path(args.log_dir) if args.log_dir else ROOT / "logs" / f"{run_tag}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    log_dir.mkdir(parents=True, exist_ok=True)
    progress_file = ROOT / "v4_3_runtime" / f"live_progress_{run_tag}.json"
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    logger = JsonlEventLogger(log_dir / "events.jsonl")
    oracle.event_sink = logger

    manifest: Dict[str, Any] = {
        "run_id": log_dir.name,
        "arm": args.arm,
        "started_at_utc": started_utc,
        "mode": args.mode,
        "seed": args.seed,
        "scenario": args.scenario,
        "model": oracle.model,
        "prompt_version": PROMPT_VERSION_V4_3,
        "mask_mode": oracle.mask_mode,
        "max_concurrency": oracle.max_concurrency,
        "max_retries": oracle.max_retries,
        "timeout_sec": oracle.timeout,
        "cache_file": str(cache_file),
        "cache_entries_loaded": len(oracle._cache),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    (log_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger({"event": "run_start", "arm": args.arm, "mode": args.mode, "seed": args.seed, "model": oracle.model})

    run_t0 = time.perf_counter()
    engine_ref: list[SimulationEngine] = []

    def on_progress(info: Dict[str, Any]) -> None:
        st = oracle.stats.summary()
        day_i = info["day_idx"]
        tot_d = info["total_days"]
        pct = (day_i + 1) / max(1, tot_d)
        elapsed = time.perf_counter() - run_t0
        eta_h = ((elapsed / max(0.01, pct)) - elapsed) / 3600.0 if day_i >= 21 else 0.0

        # Live corporate/microstructure health snapshot for Hydrogen supervisor!
        health: Dict[str, Any] = {}
        if engine_ref:
            eng = engine_ref[0]
            nc_lev = eng.agent_map.get("NC_LEV_HIGH")
            lab_fr = eng.agent_map.get("LAB_FRONTIER")
            pred = eng.agent_map.get("PREDATOR_APEX")
            mm_pnl = sum(
                (eng.exchange.equity(m.agent_id) / 1e6 - m.init_futures_cash) - eng.exchange.accounts[m.agent_id].net_deposits / 1e6
                for m in eng.mm_agents
            )
            health = {
                "nc_lev_op_cash": round(nc_lev.physical.operating_cash, 0) if (nc_lev and nc_lev.physical) else 0,
                "nc_lev_fut_eq": round(eng.exchange.equity("NC_LEV_HIGH") / 1e6, 0),
                "nc_lev_bankrupt": bool(eng.exchange.accounts["NC_LEV_HIGH"].is_bankrupt),
                "lab_fr_op_cash": round(lab_fr.physical.operating_cash, 0) if (lab_fr and lab_fr.physical) else 0,
                "lab_fr_fut_eq": round(eng.exchange.equity("LAB_FRONTIER") / 1e6, 0),
                "lab_fr_dd": round(lab_fr.transfer_adjusted_drawdown(), 3) if lab_fr else 0.0,
                "mm_sum_pnl": round(mm_pnl, 0),
                "pred_pnl": round((eng.exchange.equity("PREDATOR_APEX") / 1e6 - pred.init_futures_cash) - eng.exchange.accounts["PREDATOR_APEX"].net_deposits / 1e6, 0) if pred else 0,
                "total_liqs": len(eng.exchange.liquidations),
                "pos_limit_rejections": eng.exchange.pos_limit_rejections,
            }

        payload = {
            **info,
            "arm": args.arm,
            "pct_complete": round(pct * 100.0, 1),
            "wall_min": round(elapsed / 60.0, 2),
            "eta_hours": round(max(0.0, eta_h), 2),
            "api_calls": st["api_calls"],
            "cache_hits": st["local_disk_cache_hits"],
            "fallbacks": st["fallbacks"],
            "invalid_responses": st["invalid_responses"],
            "prompt_tokens": st["prompt_tokens"],
            "completion_tokens": st["completion_tokens"],
            "reasoning_tokens": st["reasoning_tokens"],
            "health": health,
            "updated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        progress_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{args.arm} | Day {day_i:4d}/{tot_d} | {info['date']}] M1=${info['m1_price']:.2f} Spot=${info['spot_index']:.2f} "
            f"| api={st['api_calls']} hit={st['local_disk_cache_hits']} fb={st['fallbacks']} inv={st['invalid_responses']} "
            f"| liq={health.get('total_liqs', 0)} mm_pnl=${health.get('mm_sum_pnl', 0)/1e3:+.0f}k "
            f"| wall={elapsed / 60.0:.1f}m ETA={eta_h:.2f}h err={info['conservation_err']}",
            flush=True,
        )

    if args.mode == "pilot":
        wrapped = _SelectivePilotOracle(oracle, PILOT_DATES, PILOT_AGENTS)
        cfg = SimulationConfig.v4_3_preset(
            arm=args.arm,
            seed=args.seed,
            scenario=args.scenario,
            oracle=wrapped,
            record_decisions=True,
            forced_wakeup_dates=PILOT_DATES,
            forced_wakeup_agents=PILOT_AGENTS,
            max_days=args.max_days,
            progress_callback=on_progress,
        )
    else:
        cfg = SimulationConfig.v4_3_preset(
            arm=args.arm,
            seed=args.seed,
            scenario=args.scenario,
            oracle=oracle,
            record_decisions=True,
            max_days=args.max_days,
            progress_callback=on_progress,
        )

    eng = SimulationEngine(cfg)
    engine_ref.append(eng)
    try:
        res = eng.run()
    except Exception as exc:
        manifest.update(status="INTERRUPTED", error_type=type(exc).__name__, error_msg=str(exc)[:300], usage_summary=oracle.stats.summary())
        (log_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logger.close()
        raise

    out_dir = ROOT / "outputs" / log_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    res.daily_df.to_csv(out_dir / f"{run_tag}_daily.csv", index=False)
    res.agent_summary_df.to_csv(out_dir / f"{run_tag}_agents.csv", index=False)
    res.liquidations_df.to_csv(out_dir / f"{run_tag}_liquidations.csv", index=False)
    dec_compact = [
        {k: v for k, v in d.items() if k not in ("prompt", "system_prompt", "prefix_user", "suffix_user")}
        for d in res.decisions
    ]
    (out_dir / f"{run_tag}_decisions.json").write_text(json.dumps(dec_compact, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{run_tag}_lifecycle.json").write_text(json.dumps(res.lifecycle_events, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{run_tag}_cheap_talk.json").write_text(json.dumps(res.cheap_talk_events, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = oracle.stats.summary()
    (out_dir / f"{run_tag}_usage.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (log_dir / "usage_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    transcript_path = log_dir / "decisions_transcript.jsonl"
    if args.save_transcript:
        with transcript_path.open("w", encoding="utf-8") as f:
            for rec in res.decisions:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    facts = compute_stylized_facts(res)
    checks = audit_result(res)
    checks["model_requests"] = stats["total_requests"] > 0 and (args.mode == "pilot" or stats["total_requests"] == len(res.decisions))
    gate_ok = all(checks.values()) and (stats["fallbacks"] == 0 or args.allow_fallbacks)

    validation = {
        "validated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arm": args.arm,
        "seed": args.seed,
        "prompt_version": PROMPT_VERSION_V4_3,
        "mode": args.mode,
        "gate_pass": gate_ok,
        "checks": checks,
        "fallbacks": stats["fallbacks"],
        "invalid_responses": stats["invalid_responses"],
        "max_abs_conservation_err": res.max_abs_conservation_err,
        "zero_vol_days": int((res.daily_df["total_volume"] == 0).sum()),
        "m1_liquidity": m1_liquidity_diagnostics(res.daily_df),
        "bfly_gt_20c_days": int((res.daily_df["butterfly_q1"].abs() > 0.20).sum()),
        "bfly_gt_50c_days": int((res.daily_df["butterfly_q1"].abs() > 0.50).sum()),
        "curve_avg_spread_usd": float(res.daily_df["curve_avg_spread"].mean()),
        "curve_zero_vol_frac": float(res.daily_df["curve_zero_vol_frac"].mean()),
        "far_12m_24m_avg_spread_usd": float(res.daily_df["far_12m_24m_avg_spread"].mean()),
        "far_12m_24m_zero_vol_frac": float(res.daily_df["far_12m_24m_zero_vol_frac"].mean()),
        "total_trades": res.total_trades,
        "spread_volume": int(res.daily_df["spread_volume"].sum()),
        "wakeups": len(res.decisions),
        "elapsed_hours": round(res.elapsed_sec / 3600.0, 3),
        "usage": stats,
        "facts": {k: v for k, v in facts.items() if k not in ("lead_lag_corr", "lead_lag_true_corr", "info_delays")},
        "role_welfare": role_welfare_table(res).to_dict(orient="records"),
    }
    (out_dir / f"{run_tag}_validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest.update({
        "finished_at_utc": _utc_now(),
        "status": "PASS_ZERO_FALLBACKS" if gate_ok else "FAILED_GATE",
        "output_dir": str(out_dir),
        "elapsed_sec": round(res.elapsed_sec, 2),
        "total_trades": res.total_trades,
        "max_abs_conservation_err": res.max_abs_conservation_err,
        "wakeups": len(res.decisions),
        "usage_summary": stats,
        "decisions_transcript_sha256": _sha256(transcript_path) if args.save_transcript else None,
    })
    (log_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger({"event": "run_end", "status": manifest["status"], "elapsed_sec": round(res.elapsed_sec, 1), "usage": stats})
    logger.close()

    print(f"\n=== DONE [{args.arm}] in {res.elapsed_sec / 60.0:.1f} min | gate={gate_ok} | err={res.max_abs_conservation_err} ===", flush=True)
    print(role_welfare_table(res)[["role", "count", "futures_pnl", "physical_pnl", "liquidations", "margin_call_days"]].to_string(index=False), flush=True)
    if not gate_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
