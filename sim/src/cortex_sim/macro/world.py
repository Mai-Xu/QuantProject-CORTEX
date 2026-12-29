"""Structural physical GPU compute economy: macro factors, lagged supply pipeline, multi-gen GPUs & index governance (v4.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .events import WorldEvent, event_by_occur_day


@dataclass
class PhysicalState:
    day_idx: int
    fed_rate: float               # annualized decimal (e.g. 0.0433)
    credit_spread: float          # annualized decimal (e.g. 0.055)
    copper_idx: float             # normalized (1.0 = early 2023)
    power_price: float            # USD / MWh
    grid_cap_gpu: float           # max energizable H100-eq capacity (in 1000-GPU units)
    cowos_throughput: float       # multiplier on GPU delivery rate
    gpu_delay_days: float         # base shipment lag (trading days)
    grid_lag_days: float          # energization lag (trading days)
    k_active: float               # active energized H100-eq capacity (1000-GPU units)
    k_pipeline: float             # ordered + delivered awaiting energization
    effective_supply: float       # min(k_active, grid_cap_gpu) after any physical withholding
    train_demand: float           # training demand (1000-GPU units)
    infer_demand_raw: float       # underlying inference demand before efficiency/Jevons
    infer_demand_eff: float       # net inference demand after efficiency & Jevons paradox
    total_demand: float           # train + infer_eff
    utilization: float            # clip(total_demand / effective_supply, 0.25, 0.985)
    tech_efficiency: float        # algorithmic efficiency index (1.0 = early 2023)
    jevons_mult: float            # lagged inference rebound multiplier from lower compute cost
    gen_sub: float                # next-gen substitution factor (1.0 = H100 flagship; >1 depresses H100)
    api_price_idx: float          # downstream API revenue per normalized GPU-hr (USD/GPU-hr)
    mc_elec_usd: float            # marginal electricity+cooling operating cost (USD/GPU-hr)
    spot_true: float              # true instantaneous clearing spot price (USD/GPU-hr)
    spot_index: float             # official published lagged/smoothed spot index (USD/GPU-hr)
    crunch_spread: float          # api_price_idx - spot_true
    # v4.3 multi-generation GPU & spot index governance telemetry (all defaulted for compatibility)
    gen1_spot_true: float = 0.0
    gen2_spot_true: float = 0.0
    gen2_spot_norm_true: float = 0.0
    gen1_spot_index: float = 0.0
    gen2_spot_norm_index: float = 0.0
    gen2_perf_ratio: float = 2.0
    gen2_cf_published: float = 2.0
    gen2_share: float = 0.05
    benchmark_true_unmanip: float = 0.0
    giant_withhold_frac: float = 0.0
    giant_quote_skew: float = 0.0
    index_manip_bps: float = 0.0
    outlier_trimmed: bool = False
    surveillance_flag: bool = False


@dataclass
class _DecayingShock:
    attr: str
    value: float
    decay: float


class PhysicalWorld:
    """Causal multi-factor physical supply-demand simulation for GPU compute (2023-2026)."""

    def __init__(
        self,
        events: List[WorldEvent],
        seed: int = 42,
        enable_capex_feedback: bool = False,
        symmetric_index: bool = False,
        light_index_smoothing: bool = False,
        gpu_model_regime: str = "single",
        index_governance: str = "cortex",
        giant_market_share: float = 0.35,
    ) -> None:
        self.events = events
        self.events_by_day = event_by_occur_day(events)
        self.rng = np.random.default_rng(seed)
        self.multigen_rng = np.random.default_rng(seed + 4301)
        self.enable_capex_feedback = enable_capex_feedback
        self.symmetric_index = symmetric_index
        self.light_index_smoothing = light_index_smoothing
        self.gpu_model_regime = gpu_model_regime
        self.index_governance = index_governance
        self.giant_market_share = max(0.05, min(0.55, float(giant_market_share)))

        # Base macro state (Jan 2023)
        self.fed_rate = 0.0433
        self.credit_spread = 0.0520
        self.copper_idx = 1.00
        self.power_price = 62.0        # USD/MWh
        self.grid_cap_gpu = 165.0      # ample in 2023; becomes binding in late 2025!
        self.cowos_throughput = 0.90
        self.gpu_delay_days = 68.0
        self.tech_efficiency = 1.00
        self.eff_lagged = 1.00         # slow EMA driving Jevons rebound (lag ~110 trading days)
        self.gen_sub = 1.00
        self.api_price_idx = 6.20      # USD revenue per H100-hr equivalent in early 2023
        self.order_cadence = 0.43      # baseline new orders per day (1k-GPU units)

        # Capacity & demand (in 1k-GPU units)
        self.k_active = 100.0
        self.train_demand = 71.0
        self.infer_demand_raw = 24.5

        # Two-stage discrete arrival queues: day_idx -> quantity arriving
        self._deliver_queue: Dict[int, float] = {}
        self._energize_queue: Dict[int, float] = {}
        for d in range(1, 130):
            if d <= 55:
                self._energize_queue[d] = 0.14
            else:
                self._deliver_queue[d - 40] = self._deliver_queue.get(d - 40, 0.0) + 0.16

        self._shocks: List[_DecayingShock] = []
        self._noise_ar = 0.0
        self._gen_spread_ar = 0.0
        self._prev_spot_true = 4.65
        self._prev_spot_index = 4.65
        self._prev_bench_true = 4.65
        self._prev_gen1_true = 4.65
        self._prev_gen1_index = 4.65
        self._prev_gen2_norm_true = 4.85
        self._prev_gen2_norm_index = 4.85
        self._published_cf_gen2 = 1.85
        self.history: List[PhysicalState] = []
        self.spot_index_history: List[float] = []
        self.gen1_spot_index_history: List[float] = []
        self.gen2_spot_norm_index_history: List[float] = []
        # v4 damped financial -> physical feedback state
        self._capex_mult_ema: float = 1.0
        self._demand_mult_ema: float = 1.0
        self._distress_spread_ema: float = 0.0
        self._baseline_k_active_ref: float = self.k_active
        self._cum_fb_eff_boost: float = 1.0

    def _active_shock_sum(self, attr: str) -> float:
        return sum(s.value for s in self._shocks if s.attr == attr)

    def _apply_events(self, day_idx: int) -> List[WorldEvent]:
        today = self.events_by_day.get(day_idx, [])
        for ev in today:
            if ev.is_rumor:
                continue
            if ev.half_life_days > 0:
                decay = math.exp(-math.log(2.0) / ev.half_life_days)
                if ev.copper_delta:
                    self._shocks.append(_DecayingShock("copper", ev.copper_delta, decay))
                if ev.power_price_delta:
                    self._shocks.append(_DecayingShock("power", ev.power_price_delta, decay))
                if ev.grid_cap_delta:
                    self._shocks.append(_DecayingShock("grid_mult", ev.grid_cap_delta, decay))
                if ev.gpu_delay_delta:
                    self._shocks.append(_DecayingShock("delay", ev.gpu_delay_delta, decay))
                if ev.train_demand_delta:
                    self._shocks.append(_DecayingShock("train_mult", ev.train_demand_delta, decay))
                if ev.infer_demand_delta:
                    self._shocks.append(_DecayingShock("infer_mult", ev.infer_demand_delta, decay))
                if ev.credit_spread_bps:
                    self._shocks.append(_DecayingShock("spread", ev.credit_spread_bps / 10_000.0, decay))
                if ev.order_flow_delta:
                    self._shocks.append(_DecayingShock("order_mult", ev.order_flow_delta, decay))
            else:
                self.fed_rate = max(0.0, min(0.12, self.fed_rate + ev.fed_bps / 10_000.0))
                self.credit_spread = max(0.015, min(0.14, self.credit_spread + ev.credit_spread_bps / 10_000.0))
                self.copper_idx = max(0.55, min(1.85, self.copper_idx * (1.0 + ev.copper_delta)))
                self.power_price = max(35.0, min(160.0, self.power_price + ev.power_price_delta))
                self.grid_cap_gpu = max(60.0, self.grid_cap_gpu * (1.0 + ev.grid_cap_delta))
                self.cowos_throughput = max(0.45, min(2.20, self.cowos_throughput * (1.0 + ev.cowos_delta)))
                self.gpu_delay_days = max(25.0, min(145.0, self.gpu_delay_days + ev.gpu_delay_delta))
                self.train_demand = max(20.0, self.train_demand * (1.0 + ev.train_demand_delta))
                self.infer_demand_raw = max(10.0, self.infer_demand_raw * (1.0 + ev.infer_demand_delta))
                self.tech_efficiency = max(0.80, self.tech_efficiency * (1.0 + ev.efficiency_delta))
                self.gen_sub = max(0.85, self.gen_sub * (1.0 + ev.gen_sub_delta))
                self.api_price_idx = max(1.40, self.api_price_idx * (1.0 + ev.api_price_delta))
                self.order_cadence = max(0.08, self.order_cadence * (1.0 + ev.order_flow_delta))
        return today

    def _aggregate_governed_index(self, true_val: float, giant_quote_skew: float) -> tuple[float, float, bool, bool]:
        """Compute published benchmark from 5-provider panel under weak vs CORTEX governance."""
        if abs(giant_quote_skew) <= 1e-6:
            return true_val, 0.0, False, False

        w_giant = self.giant_market_share
        rem = 1.0 - w_giant
        # 4 competitive providers splitting remaining share
        base_weights = [w_giant, rem * 0.34, rem * 0.28, rem * 0.22, rem * 0.16]
        comp_noise = self.multigen_rng.normal(0.0, 0.0035, size=4)
        quotes = [
            max(0.50, true_val * (1.0 + giant_quote_skew)),
            *[max(0.50, true_val * (1.0 + float(eps))) for eps in comp_noise],
        ]

        if self.index_governance == "weak":
            agg = sum(w * q for w, q in zip(base_weights, quotes))
            manip_bps = ((agg / max(0.50, true_val)) - 1.0) * 10_000.0
            return agg, manip_bps, False, False

        # CORTEX 4-pillar anti-manipulation oracle:
        # 1) Cross-provider median outlier trimming (>5% deviation dropped to weight 0)
        # 2) Single-provider weight cap <= 20%
        med = float(np.median(quotes))
        trimmed = False
        surv_flag = abs(giant_quote_skew) > 0.05
        kept_w: List[float] = []
        for idx, (w, q) in enumerate(zip(base_weights, quotes)):
            if abs(q - med) / max(0.50, med) > 0.05:
                kept_w.append(0.0)
                if idx == 0:
                    trimmed = True
            else:
                kept_w.append(min(0.20, w))
        # Iterative cap renormalization so no surviving provider exceeds 20% unless <5 providers remain
        for _ in range(4):
            tot_w = sum(kept_w)
            if tot_w <= 1e-9:
                return med, 0.0, True, surv_flag
            kept_w = [w / tot_w for w in kept_w]
            if not any(w > 0.2001 for w in kept_w):
                break
            # Cap at 0.20 only for provider 0 (dominant giant) when >=2 others survive
            if kept_w[0] > 0.20 and sum(kept_w[1:]) > 1e-6:
                excess = kept_w[0] - 0.20
                kept_w[0] = 0.20
                other_sum = sum(kept_w[1:])
                for j in range(1, len(kept_w)):
                    kept_w[j] += excess * (kept_w[j] / other_sum)
                break
        agg = sum(w * q for w, q in zip(kept_w, quotes))
        manip_bps = ((agg / max(0.50, true_val)) - 1.0) * 10_000.0
        return agg, manip_bps, trimmed, surv_flag

    def step(
        self,
        day_idx: int,
        far_futures_usd: Optional[float] = None,
        avg_capex_adj: float = 0.0,
        avg_demand_adj: float = 0.0,
        neocloud_distress_frac: float = 0.0,
        v4_feedback: bool = False,
        giant_quote_skew: float = 0.0,
        giant_withhold_frac: float = 0.0,
    ) -> PhysicalState:
        # Decay transient shocks
        next_shocks: List[_DecayingShock] = []
        for s in self._shocks:
            s.value *= s.decay
            if abs(s.value) > 1e-4:
                next_shocks.append(s)
        self._shocks = next_shocks

        # Apply new shocks occurring today
        self._apply_events(day_idx)

        # v4 financial-accelerator credit spread response to leveraged Neocloud distress
        if self.enable_capex_feedback and v4_feedback:
            target_distress_sp = max(0.0, min(0.018, 0.016 * max(0.0, min(1.0, neocloud_distress_frac))))
            self._distress_spread_ema = 0.92 * self._distress_spread_ema + 0.08 * target_distress_sp
        else:
            self._distress_spread_ema = 0.0

        copper_now = max(0.55, self.copper_idx * (1.0 + self._active_shock_sum("copper")))
        power_now = max(35.0, self.power_price + self._active_shock_sum("power"))
        spread_now = max(0.015, min(0.16, self.credit_spread + self._active_shock_sum("spread") + self._distress_spread_ema))
        delay_now = max(20.0, self.gpu_delay_days + self._active_shock_sum("delay"))
        grid_lag_now = max(25.0, 48.0 + 38.0 * (copper_now - 1.0))

        grid_growth = 0.00138 / (1.0 + 0.30 * max(0.0, copper_now - 1.0))
        self.grid_cap_gpu *= 1.0 + grid_growth

        self.train_demand *= 1.0 + 0.00068
        self.infer_demand_raw *= 1.0 + 0.00126
        self.tech_efficiency *= 1.0 + 0.00015
        self.api_price_idx *= 1.0 + 0.00048
        self.k_active *= 1.0 - 0.00032

        self.copper_idx += 0.003 * (1.05 - self.copper_idx)
        self.power_price += 0.008 * (68.0 - self.power_price)

        self.eff_lagged += (self.tech_efficiency - self.eff_lagged) / 115.0
        jevons_mult = self.eff_lagged ** 0.72

        arrived_deliv = self._deliver_queue.pop(day_idx, 0.0)
        if arrived_deliv > 0.0:
            en_day = day_idx + int(round(grid_lag_now))
            self._energize_queue[en_day] = self._energize_queue.get(en_day, 0.0) + arrived_deliv

        arrived_active = self._energize_queue.pop(day_idx, 0.0)
        self.k_active += arrived_active

        wacc = self.fed_rate + spread_now
        rate_damp = max(0.65, min(1.30, 1.0 - 2.2 * (wacc - 0.095)))
        copper_damp = max(0.70, min(1.25, 1.0 - 0.35 * (copper_now - 1.0)))
        new_orders = self.order_cadence * self.cowos_throughput * rate_damp * copper_damp
        new_orders *= max(0.3, 1.0 + self._active_shock_sum("order_mult"))

        if self.enable_capex_feedback and far_futures_usd is not None:
            breakeven = 2.15 * (1.0 + 3.0 * (wacc - 0.095)) * (1.0 + 0.20 * (copper_now - 1.0))
            profit_sig = max(-0.45, min(0.60, (far_futures_usd - breakeven) / breakeven))
            if v4_feedback:
                raw_mult = max(0.68, min(1.32, 1.0 + 0.28 * profit_sig + 0.30 * max(-0.5, min(0.5, avg_capex_adj))))
                self._capex_mult_ema = 0.94 * self._capex_mult_ema + 0.06 * raw_mult
                cap_ratio = self.k_active / max(40.0, self.grid_cap_gpu)
                if cap_ratio > 1.15:
                    self._capex_mult_ema = min(self._capex_mult_ema, 0.92)
                elif cap_ratio < 0.65:
                    self._capex_mult_ema = max(self._capex_mult_ema, 1.06)
                new_orders *= self._capex_mult_ema
            else:
                new_orders *= max(0.35, 1.0 + 0.55 * profit_sig + 0.35 * avg_capex_adj)

        deliv_day = day_idx + int(round(delay_now))
        self._deliver_queue[deliv_day] = self._deliver_queue.get(deliv_day, 0.0) + new_orders

        k_pipeline = sum(self._deliver_queue.values()) + sum(self._energize_queue.values())

        grid_cap_eff = self.grid_cap_gpu * max(0.6, 1.0 + self._active_shock_sum("grid_mult")) * (self.gen_sub ** 0.85)
        raw_eff_supply = max(20.0, min(self.k_active, grid_cap_eff))
        # Physical capacity withholding by a dominant cloud giant (real physical supply contraction!)
        w_frac = max(0.0, min(0.25, float(giant_withhold_frac)))
        eff_supply = max(15.0, raw_eff_supply * (1.0 - self.giant_market_share * w_frac))

        t_dem = self.train_demand * max(0.5, 1.0 + self._active_shock_sum("train_mult"))
        i_dem_raw = self.infer_demand_raw * max(0.5, 1.0 + self._active_shock_sum("infer_mult"))

        if self.enable_capex_feedback and v4_feedback and far_futures_usd is not None:
            curve_dem_sig = max(-0.14, min(0.14, (3.10 - far_futures_usd) * 0.07))
            raw_dem_mult = max(0.82, min(1.18, 1.0 + 0.45 * max(-0.35, min(0.25, avg_demand_adj)) + curve_dem_sig))
            self._demand_mult_ema = 0.94 * self._demand_mult_ema + 0.06 * raw_dem_mult
            if far_futures_usd > 4.20:
                self._cum_fb_eff_boost = min(1.12, self._cum_fb_eff_boost * 1.00035)
            eff_used = self.tech_efficiency * self._cum_fb_eff_boost
            t_dem *= self._demand_mult_ema
            i_dem_raw *= (0.5 + 0.5 * self._demand_mult_ema)
        else:
            eff_used = self.tech_efficiency

        i_dem_eff = i_dem_raw * (eff_used ** -0.78) * jevons_mult
        t_dem_eff = t_dem * (eff_used ** -0.35)
        tot_dem = t_dem_eff + i_dem_eff

        raw_util = tot_dem / eff_supply
        util = float(max(0.30, min(0.955, raw_util if raw_util <= 0.88 else 0.88 + 0.075 * math.tanh((raw_util - 0.88) / 0.14))))

        mc_elec = (power_now / 1000.0) * 1.45 + 0.72

        self._noise_ar = 0.82 * self._noise_ar + float(self.rng.normal(0.0, 0.0095))
        scarcity = (util / (1.0 - util)) ** 0.56
        spot_true = mc_elec + (0.86 / (self.gen_sub ** 0.72)) * scarcity * math.exp(self._noise_ar)
        spot_true = float(max(1.30, min(7.50, spot_true)))

        # --- Multi-generation GPU pricing (GEN1 flagship vs GEN2 next-gen) ---
        # Uses separate multigen_rng so legacy single-model rng sequence is 100% untouched!
        self._gen_spread_ar = 0.94 * self._gen_spread_ar + float(self.multigen_rng.normal(0.0, 0.014))
        gen2_perf_ratio = float(min(2.30, 1.85 + 0.35 * max(0.0, self.gen_sub - 1.0) + 0.14 * (day_idx / 1044.0)))
        if day_idx % 63 == 0:
            self._published_cf_gen2 = round(gen2_perf_ratio, 3)
        # Active GEN2 market share ramps from 5% (2023) to ~58% (late 2026) as next-gen deploys
        ramp_t = max(0.0, (day_idx - 320.0) / 720.0)
        gen2_share = float(max(0.05, min(0.62, 0.05 + 0.42 * (ramp_t ** 1.35) + 0.25 * max(0.0, self.gen_sub - 1.0))))
        # Rollout scarcity premium for GEN2 peaks around early/mid 2025, while GEN1 suffers gradual obsolescence discount
        rollout_prem = 0.24 * math.exp(-((day_idx - 560.0) / 165.0) ** 2)
        gen1_spot_true = float(max(1.05, min(7.50, spot_true * (1.0 - 0.18 * gen2_share) * math.exp(-0.55 * self._gen_spread_ar))))
        gen2_spot_norm_true = float(max(1.20, min(8.20, spot_true * (1.0 + rollout_prem + 0.09 * gen2_share) * math.exp(0.65 * self._gen_spread_ar))))
        gen2_spot_true = float(gen2_spot_norm_true * gen2_perf_ratio)

        # Select benchmark according to gpu_model_regime
        if self.gpu_model_regime == "conversion_factor_unified":
            bench_unmanip = (1.0 - gen2_share) * gen1_spot_true + gen2_share * (gen2_spot_true / self._published_cf_gen2)
        elif self.gpu_model_regime == "naive_static_merge":
            # Static 50/50 weights & fixed stale 1.50x conversion ratio -> structural cross-model basis drift!
            bench_unmanip = 0.50 * gen1_spot_true + 0.50 * (gen2_spot_true / 1.50)
        elif self.gpu_model_regime == "split_single_model":
            bench_unmanip = gen1_spot_true
        else:
            bench_unmanip = spot_true

        # Apply spot index governance & any dominant-giant quote skewing
        q_skew = max(-0.25, min(0.25, float(giant_quote_skew)))
        bench_published_true, manip_bps, out_trim, surv_flag = self._aggregate_governed_index(bench_unmanip, q_skew)

        # Official published spot index: 1-day lag + light/standard smoothing + tiny polling noise
        if self.symmetric_index:
            spot_index = bench_published_true
            gen1_idx = gen1_spot_true
            gen2_norm_idx = gen2_spot_norm_true
        elif day_idx == 0:
            spot_index = bench_published_true
            gen1_idx = gen1_spot_true
            gen2_norm_idx = gen2_spot_norm_true
        else:
            poll_noise = float(self.rng.normal(0.0, 0.004))
            if self.light_index_smoothing:
                spot_index = 0.85 * self._prev_bench_true + 0.15 * self._prev_spot_index + poll_noise
                gen1_idx = 0.85 * self._prev_gen1_true + 0.15 * self._prev_gen1_index + poll_noise
                gen2_norm_idx = 0.85 * self._prev_gen2_norm_true + 0.15 * self._prev_gen2_norm_index + poll_noise
            else:
                spot_index = 0.50 * self._prev_bench_true + 0.50 * self._prev_spot_index + poll_noise
                gen1_idx = 0.50 * self._prev_gen1_true + 0.50 * self._prev_gen1_index + poll_noise
                gen2_norm_idx = 0.50 * self._prev_gen2_norm_true + 0.50 * self._prev_gen2_norm_index + poll_noise
            spot_index = float(max(1.00, spot_index))
            gen1_idx = float(max(0.95, gen1_idx))
            gen2_norm_idx = float(max(1.00, gen2_norm_idx))

        self._prev_spot_true = spot_true
        self._prev_bench_true = bench_published_true
        self._prev_spot_index = spot_index
        self._prev_gen1_true = gen1_spot_true
        self._prev_gen1_index = gen1_idx
        self._prev_gen2_norm_true = gen2_spot_norm_true
        self._prev_gen2_norm_index = gen2_norm_idx
        self.spot_index_history.append(spot_index)
        self.gen1_spot_index_history.append(gen1_idx)
        self.gen2_spot_norm_index_history.append(gen2_norm_idx)

        api_rev = max(1.20, self.api_price_idx)
        st = PhysicalState(
            day_idx=day_idx,
            fed_rate=self.fed_rate,
            credit_spread=spread_now,
            copper_idx=copper_now,
            power_price=power_now,
            grid_cap_gpu=grid_cap_eff,
            cowos_throughput=self.cowos_throughput,
            gpu_delay_days=delay_now,
            grid_lag_days=grid_lag_now,
            k_active=self.k_active,
            k_pipeline=k_pipeline,
            effective_supply=eff_supply,
            train_demand=t_dem_eff,
            infer_demand_raw=i_dem_raw,
            infer_demand_eff=i_dem_eff,
            total_demand=tot_dem,
            utilization=util,
            tech_efficiency=self.tech_efficiency,
            jevons_mult=jevons_mult,
            gen_sub=self.gen_sub,
            api_price_idx=api_rev,
            mc_elec_usd=mc_elec,
            spot_true=spot_true,
            spot_index=spot_index,
            crunch_spread=api_rev - spot_true,
            gen1_spot_true=gen1_spot_true,
            gen2_spot_true=gen2_spot_true,
            gen2_spot_norm_true=gen2_spot_norm_true,
            gen1_spot_index=gen1_idx,
            gen2_spot_norm_index=gen2_norm_idx,
            gen2_perf_ratio=gen2_perf_ratio,
            gen2_cf_published=self._published_cf_gen2,
            gen2_share=gen2_share,
            benchmark_true_unmanip=bench_unmanip,
            giant_withhold_frac=w_frac,
            giant_quote_skew=q_skew,
            index_manip_bps=manip_bps,
            outlier_trimmed=out_trim,
            surveillance_flag=surv_flag,
        )
        self.history.append(st)
        return st

    def trailing_index_avg(self, k: int = 5, asset_class: str = "UNIFIED") -> float:
        if asset_class == "GEN1" and self.gen1_spot_index_history:
            sub = self.gen1_spot_index_history[-k:]
            return sum(sub) / len(sub)
        if asset_class == "GEN2" and self.gen2_spot_norm_index_history:
            sub = self.gen2_spot_norm_index_history[-k:]
            return sum(sub) / len(sub)
        if not self.spot_index_history:
            return self._prev_spot_index
        sub = self.spot_index_history[-k:]
        return sum(sub) / len(sub)
