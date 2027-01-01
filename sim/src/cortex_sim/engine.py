"""Main discrete-event / intraday-slice SimulationEngine for CORTEX Track 2 (v3 + v4 Full Ecology)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from .agents.arbitrageur import ArbitrageurAgent
from .agents.base import BaseAgent, PhysicalLedger
from .agents.hedger import AILabAgent, NeocloudAgent
from .agents.market_maker import MarketMakerAgent
from .agents.oracle import RecordingOracle, RuleBasedOracle, StrategicOracle
from .agents.predator import PredatorFundAgent
from .agents.retail_ecology import BehavioralRetailAgent, RETAIL_ARCHETYPES, RetailKOLAgent
from .agents.risk_officer import CrisisRiskOfficerAgent
from .agents.speculator import CTAAgent, MacroFundAgent, RetailTraderAgent
from .calendar import TradingCalendar
from .exchange import Exchange, ExchangeConfig
from .macro.events import WorldEvent, build_event_catalog
from .macro.info_bus import InfoBus
from .macro.world import PhysicalWorld
from .types import (
    AgentRole,
    COTReport,
    EventCategory,
    OrderType,
    SCALE,
    Side,
    TENOR_SLOTS,
    TICK_SIZE,
    VALID_COT_MODES,
    VALID_GPU_MODEL_REGIMES,
    VALID_INDEX_GOVERNANCE,
    VALID_LISTING_MODES,
    VALID_WAREHOUSE_MODES,
    WakeupReason,
    participation_ramp_factor,
    round_to_tick,
    usd_to_micro,
)


@dataclass
class SimulationConfig:
    seed: int = 42
    scenario: str = "baseline"
    enable_futures: bool = True
    symmetric_info: bool = False
    enable_capex_feedback: bool = False
    slices_per_day: int = 6
    check_conservation_every_day: bool = True
    exchange_config: ExchangeConfig = field(default_factory=ExchangeConfig)
    oracle: Optional[StrategicOracle] = None
    record_decisions: bool = False
    forced_wakeup_dates: Optional[Set[str]] = None
    forced_wakeup_agents: Optional[Set[str]] = None
    label: str = "World_B"
    participation_floor: float = 1.0
    participation_ramp_days: int = 0
    # v4 modular feature flags (all defaulted False so legacy v3 World A/B baselines stay 100% reproducible!)
    v4_mode: bool = False
    enable_native_spreads: bool = False
    enable_cot_predator: bool = False
    enable_multihop_info: bool = False
    enable_behavioral_retail: bool = False
    enable_endogenous_lifecycle: bool = False
    enable_crisis_officers: bool = False
    enable_microstructure_v4: bool = False
    enable_cheap_talk: bool = False
    enable_kol_llm: bool = False
    cot_lag_days: int = 3
    cot_period_days: int = 5
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None
    max_days: Optional[int] = None
    # v4.3 modular realism & institutional-design switches (all defaulted to legacy behavior!)
    v43_realism: bool = False
    listing_mode: str = "classic_5"                 # classic_5 | sparse_quarterly_24m | dense_monthly_24m
    warehouse_collateral_mode: str = "none"         # none | im_only | im_plus_vm_repo | loose_no_haircut
    cot_disclosure_mode: str = "delayed_3d"         # delayed_3d | realtime | delayed_10d | opaque
    gpu_model_regime: str = "single"                # single | conversion_factor_unified | naive_static_merge | split_single_model
    index_governance: str = "cortex"                # cortex | weak
    enable_giant_manipulation: bool = False
    giant_market_share: float = 0.35

    @classmethod
    def v4_preset(
        cls,
        seed: int = 42,
        scenario: str = "baseline",
        oracle: Optional[StrategicOracle] = None,
        record_decisions: bool = False,
        label: str = "World_V4_Full",
        slices_per_day: int = 6,
        **overrides: Any,
    ) -> "SimulationConfig":
        """Full CORTEX v4 preset enabling all 3 phases with exact conservation & anti-butterfly guardrails."""
        ex_cfg = overrides.pop("exchange_config", ExchangeConfig())
        ex_cfg = replace(
            ex_cfg,
            enable_native_spreads=overrides.get("enable_native_spreads", True),
            fast_ema=overrides.get("enable_microstructure_v4", True),
        )
        kw: Dict[str, Any] = dict(
            seed=seed,
            scenario=scenario,
            enable_futures=True,
            symmetric_info=False,
            enable_capex_feedback=True,
            slices_per_day=slices_per_day,
            check_conservation_every_day=True,
            exchange_config=ex_cfg,
            oracle=oracle,
            record_decisions=record_decisions,
            label=label,
            participation_floor=1.0,
            participation_ramp_days=0,
            v4_mode=True,
            enable_native_spreads=True,
            enable_cot_predator=True,
            enable_multihop_info=True,
            enable_behavioral_retail=True,
            enable_endogenous_lifecycle=True,
            enable_crisis_officers=True,
            enable_microstructure_v4=True,
            enable_cheap_talk=True,
            enable_kol_llm=True,
        )
        kw.update(overrides)
        return cls(**kw)

    @classmethod
    def v4_3_preset(
        cls,
        arm: str = "baseline_dfb",
        seed: int = 42,
        scenario: str = "baseline",
        oracle: Optional[StrategicOracle] = None,
        record_decisions: bool = False,
        slices_per_day: int = 6,
        **overrides: Any,
    ) -> "SimulationConfig":
        """CORTEX v4.3 controlled-variable research preset (single shared baseline + clean 1-variable arms)."""
        # Base CORTEX v4.3 reference arm:
        # DFB ON | Sparse Quarterly 1-27m | Pure Cash Margin | Delayed 3d COT | Unified Conversion-Factor GPU | Competitive
        base_kw: Dict[str, Any] = dict(
            seed=seed,
            scenario=scenario,
            enable_futures=True,
            symmetric_info=False,
            enable_capex_feedback=True,
            slices_per_day=slices_per_day,
            check_conservation_every_day=True,
            oracle=oracle,
            record_decisions=record_decisions,
            label=f"V4_3_{arm}",
            participation_floor=1.0,
            participation_ramp_days=0,
            v4_mode=True,
            v43_realism=True,
            enable_native_spreads=True,
            enable_cot_predator=True,
            enable_multihop_info=True,
            enable_behavioral_retail=True,
            enable_endogenous_lifecycle=True,
            enable_crisis_officers=True,
            enable_microstructure_v4=True,
            enable_cheap_talk=True,
            enable_kol_llm=True,
            listing_mode="sparse_quarterly_24m",
            warehouse_collateral_mode="none",
            cot_disclosure_mode="delayed_3d",
            cot_lag_days=3,
            cot_period_days=5,
            gpu_model_regime="conversion_factor_unified",
            index_governance="cortex",
            enable_giant_manipulation=False,
            giant_market_share=0.35,
        )
        ex_kw: Dict[str, Any] = dict(
            enable_native_spreads=True,
            fast_ema=True,
            settlement_avg_days=5,
            warehouse_collateral_mode="none",
            m1_expiry_pos_limit_share=0.15,
        )

        if arm == "baseline_dfb":
            pass
        elif arm == "nodfb":
            base_kw["enable_capex_feedback"] = False
        elif arm == "warehouse_im_only":
            base_kw["warehouse_collateral_mode"] = "im_only"
            ex_kw["warehouse_collateral_mode"] = "im_only"
        elif arm == "warehouse_im_plus_vm_repo":
            base_kw["warehouse_collateral_mode"] = "im_plus_vm_repo"
            ex_kw["warehouse_collateral_mode"] = "im_plus_vm_repo"
        elif arm == "warehouse_loose":
            base_kw["warehouse_collateral_mode"] = "loose_no_haircut"
            ex_kw["warehouse_collateral_mode"] = "loose_no_haircut"
        elif arm == "cot_realtime":
            base_kw["cot_disclosure_mode"] = "realtime"
            base_kw["cot_lag_days"] = 0
            base_kw["cot_period_days"] = 1
        elif arm == "cot_delayed_10d":
            base_kw["cot_disclosure_mode"] = "delayed_10d"
            base_kw["cot_lag_days"] = 10
            base_kw["cot_period_days"] = 10
        elif arm == "cot_opaque":
            base_kw["cot_disclosure_mode"] = "opaque"
            base_kw["cot_lag_days"] = 3
            base_kw["cot_period_days"] = 5
        elif arm == "term_dense_monthly":
            base_kw["listing_mode"] = "dense_monthly_24m"
        elif arm == "term_classic_5":
            base_kw["listing_mode"] = "classic_5"
        elif arm == "multigen_split":
            base_kw["gpu_model_regime"] = "split_single_model"
        elif arm == "multigen_naive":
            base_kw["gpu_model_regime"] = "naive_static_merge"
        elif arm == "manip_weak_gov":
            base_kw["enable_giant_manipulation"] = True
            base_kw["index_governance"] = "weak"
            ex_kw["settlement_avg_days"] = 1
            ex_kw["m1_expiry_pos_limit_share"] = None
        elif arm == "manip_cortex_gov":
            base_kw["enable_giant_manipulation"] = True
            base_kw["index_governance"] = "cortex"
            ex_kw["settlement_avg_days"] = 5
            ex_kw["m1_expiry_pos_limit_share"] = 0.15
        else:
            raise ValueError(f"Unknown v4.3 experiment arm: {arm!r}")

        ex_override = overrides.pop("exchange_config", None)
        ex_cfg = replace(ex_override or ExchangeConfig(), **ex_kw)
        base_kw["exchange_config"] = ex_cfg
        base_kw.update(overrides)
        return cls(**base_kw)


@dataclass
class SimulationResult:
    label: str
    config: SimulationConfig
    daily_df: pd.DataFrame
    agent_summary_df: pd.DataFrame
    liquidations_df: pd.DataFrame
    agent_daily_total_pnl: Dict[str, List[float]]
    agent_daily_phys_pnl: Dict[str, List[float]]
    decisions: List[Dict[str, Any]]
    info_delays: Dict[str, float]
    events: List[WorldEvent]
    max_abs_conservation_err: int
    total_trades: int
    elapsed_sec: float = 0.0
    lifecycle_events: List[Dict[str, Any]] = field(default_factory=list)
    cheap_talk_events: List[Dict[str, Any]] = field(default_factory=list)


def build_default_roster(seed: int, config: Optional[SimulationConfig] = None) -> List[BaseAgent]:
    """Construct the heterogeneous market participants (78 in v3; up to 84 in v4 with Predator, KOLs & Crisis Officers)."""
    cfg = config or SimulationConfig()
    master = np.random.default_rng(seed + 777)

    def child_rng() -> np.random.Generator:
        return np.random.default_rng(int(master.integers(0, 2**31 - 1)))

    agents: List[BaseAgent] = []

    # 1. Four Industrial Short Hedgers (Neoclouds / Cloud Providers)
    v43 = bool(cfg.v43_realism)
    nc_lev = NeocloudAgent(
        agent_id="NC_LEV_HIGH",
        name="HyperScale-X",
        persona=(
            "Aggressively expanding, heavily leveraged Neocloud with expensive floating-rate GPU-backed debt (~14% senior, ~19.5% revolver) "
            "and tight operating cash cushion (always read live op_cash, cred_avail & corporate_fin). Lenders prefer 65%-85% of forward spot compute hedged, "
            "yet sharp rallies trigger daily cash variation margin calls faster than physical revenues arrive (Metallgesellschaft liquidity trap)."
        ),
        init_futures_cash=2_200_000.0 if v43 else 2_100_000.0,
        physical=PhysicalLedger(
            operating_cash=2_200_000.0 if v43 else 1_600_000.0,
            credit_limit=2_400_000.0 if v43 else 1_900_000.0,
            debt_principal=115_000_000.0,
            debt_spread_extra=0.035 if v43 else 0.025,
            revolver_spread_extra=0.055 if v43 else 0.02,
            revolver_draw_fee=0.0020 if v43 else 0.0,
            monthly_gpu_contracts=1_550.0,
        ),
        rng=child_rng(),
        hedge_horizon_months=3.0,
        reserved_share=0.15,
        fixed_opex_per_day=114_000.0 if v43 else 141_000.0,
        target_cash_floor=1_200_000.0,
        base_hedge_ratio=0.78,
    )
    nc_lev.gen2_share_init, nc_lev.gen2_share_end = 0.05, 0.55
    agents.append(nc_lev)

    nc_mid = NeocloudAgent(
        agent_id="NC_MID_CONS",
        name="CoreCompute",
        persona=(
            "Disciplined mid-sized Neocloud with moderate floating GPU debt (~12.5% senior, ~17.5% revolver), hardware depreciation overhead, "
            "and 35% reserved contracts (always read live op_cash, cred_avail & corporate_fin). Mandate: stabilize quarterly EBITDA without exhausting expensive credit."
        ),
        init_futures_cash=3_400_000.0 if v43 else 4_500_000.0,
        physical=PhysicalLedger(
            operating_cash=3_600_000.0 if v43 else 6_000_000.0,
            credit_limit=5_500_000.0 if v43 else 14_000_000.0,
            debt_principal=75_000_000.0 if v43 else 55_000_000.0,
            debt_spread_extra=0.020 if v43 else 0.005,
            revolver_spread_extra=0.050 if v43 else 0.02,
            revolver_draw_fee=0.0015 if v43 else 0.0,
            monthly_gpu_contracts=1_400.0,
        ),
        rng=child_rng(),
        hedge_horizon_months=2.8,
        reserved_share=0.35,
        fixed_opex_per_day=119_000.0 if v43 else 95_000.0,
        target_cash_floor=2_000_000.0 if v43 else 3_000_000.0,
        base_hedge_ratio=0.60,
    )
    nc_mid.gen2_share_init, nc_mid.gen2_share_end = 0.03, 0.40
    agents.append(nc_mid)

    giant_persona = (
        "Dominant tier-1 cloud giant controlling ~35% of spot compute market supply with 45% reserved contracts and strategic market-power awareness. "
        "Mandate: maximize combined physical + futures profit across cycles; in governance stress-test mode, evaluate whether tactical spot quote skewing, "
        "physical capacity withholding, or front-month positioning improves net corporate profit after accounting for foregone spot revenue and surveillance fines."
        if cfg.enable_giant_manipulation
        else (
            "Low-leverage tier-1 cloud provider with solid cash reserves, substantial hardware refresh opex, and 45% long-term reserved contracts "
            "(always read live op_cash, cred_avail & corporate_fin). Hedges selectively (25%-50%), locking far contango when futures look rich and staying agile in shortage."
        )
    )
    nc_giant = NeocloudAgent(
        agent_id="NC_GIANT_LOW",
        name="NebulaCloud",
        persona=giant_persona,
        init_futures_cash=6_000_000.0 if v43 else 7_000_000.0,
        physical=PhysicalLedger(
            operating_cash=12_000_000.0 if v43 else 20_000_000.0,
            credit_limit=14_000_000.0 if v43 else 30_000_000.0,
            debt_principal=45_000_000.0 if v43 else 25_000_000.0,
            debt_spread_extra=0.005 if v43 else -0.015,
            revolver_spread_extra=0.035 if v43 else 0.02,
            revolver_draw_fee=0.0010 if v43 else 0.0,
            monthly_gpu_contracts=2_000.0,
        ),
        rng=child_rng(),
        hedge_horizon_months=3.0,
        reserved_share=0.45,
        fixed_opex_per_day=204_000.0 if v43 else 120_000.0,
        target_cash_floor=5_000_000.0 if v43 else 8_000_000.0,
        base_hedge_ratio=0.36,
    )
    nc_giant.gen2_share_init, nc_giant.gen2_share_end = 0.08, 0.65
    agents.append(nc_giant)

    nc_spec = NeocloudAgent(
        agent_id="NC_SPEC_SMALL",
        name="VoltGPU",
        persona=(
            "Small capital-constrained regional GPU cloud with expensive floating debt (~13.5% senior, ~19% revolver), sensitive to electricity, "
            "grid delays, and margin calls. Reacts tactically to spot swings and power headlines."
        ),
        init_futures_cash=1_300_000.0 if v43 else 1_400_000.0,
        physical=PhysicalLedger(
            operating_cash=1_400_000.0 if v43 else 1_500_000.0,
            credit_limit=2_000_000.0 if v43 else 2_500_000.0,
            debt_principal=34_000_000.0 if v43 else 28_000_000.0,
            debt_spread_extra=0.030 if v43 else 0.018,
            revolver_spread_extra=0.055 if v43 else 0.02,
            revolver_draw_fee=0.0020 if v43 else 0.0,
            monthly_gpu_contracts=650.0,
        ),
        rng=child_rng(),
        hedge_horizon_months=2.2,
        reserved_share=0.20,
        fixed_opex_per_day=50_000.0 if v43 else 45_000.0,
        target_cash_floor=700_000.0 if v43 else 800_000.0,
        base_hedge_ratio=0.52,
    )
    nc_spec.gen2_share_init, nc_spec.gen2_share_end = 0.02, 0.22
    agents.append(nc_spec)

    # 2. Four Industrial Long Hedgers (AI Labs / Enterprise Tenants)
    lab_fr = AILabAgent(
        agent_id="LAB_FRONTIER",
        name="ApexAI",
        persona=(
            "Frontier foundation-model lab with heavy fixed R&D/researcher payroll burn, rigid pre-training schedules (low elasticity), "
            "premium API pricing power, modest cash runway, and expensive venture-debt credit (~16% APR). Mandate: secure multi-quarter compute budgets against spikes."
        ),
        init_futures_cash=5_500_000.0 if v43 else 8_000_000.0,
        physical=PhysicalLedger(
            operating_cash=9_500_000.0 if v43 else 25_000_000.0,
            credit_limit=8_500_000.0 if v43 else 20_000_000.0,
            debt_spread_extra=0.015 if v43 else 0.0,
            revolver_spread_extra=0.050 if v43 else 0.015,
            revolver_draw_fee=0.0020 if v43 else 0.0,
            monthly_gpu_contracts=1_450.0,
        ),
        rng=child_rng(),
        hedge_horizon_months=3.2,
        demand_elasticity=0.10,
        revenue_multiplier=1.18,
        base_hedge_ratio=0.72,
        fixed_opex_per_day=152_000.0 if v43 else 0.0,
        target_cash_floor=3_500_000.0 if v43 else 1_500_000.0,
    )
    lab_fr.gen2_share_init, lab_fr.gen2_share_end = 0.10, 0.70
    agents.append(lab_fr)

    lab_inf = AILabAgent(
        agent_id="LAB_INFERENCE",
        name="TokenFlow",
        persona=(
            "High-growth LLM API & agent startup with thin margins, fixed engineering burn, tight cash runway, and expensive venture credit (~17.5% APR). "
            "Exposed directly to downstream API price wars; must monitor Crunch Spread and cash burn closely and cut hedges if spread turns negative."
        ),
        init_futures_cash=1_900_000.0 if v43 else 2_800_000.0,
        physical=PhysicalLedger(
            operating_cash=2_600_000.0 if v43 else 4_500_000.0,
            credit_limit=3_000_000.0 if v43 else 5_500_000.0,
            debt_spread_extra=0.025 if v43 else 0.0,
            revolver_spread_extra=0.060 if v43 else 0.015,
            revolver_draw_fee=0.0025 if v43 else 0.0,
            monthly_gpu_contracts=880.0,
        ),
        rng=child_rng(),
        hedge_horizon_months=2.2,
        demand_elasticity=0.45,
        revenue_multiplier=0.88,
        base_hedge_ratio=0.50,
        fixed_opex_per_day=48_000.0 if v43 else 0.0,
        target_cash_floor=1_000_000.0 if v43 else 1_500_000.0,
    )
    lab_inf.gen2_share_init, lab_inf.gen2_share_end = 0.02, 0.30
    agents.append(lab_inf)

    lab_open = AILabAgent(
        agent_id="LAB_OPEN",
        name="OpenWeights",
        persona=(
            "Disciplined open-weight research lab with elastic training timelines, fixed R&D overhead, modest cash buffer, and expensive credit (~16% APR). "
            "Prefers buying cheap far-month backwardation and scaling back aggressively when forward curve is rich."
        ),
        init_futures_cash=1_800_000.0 if v43 else 2_200_000.0,
        physical=PhysicalLedger(
            operating_cash=3_200_000.0 if v43 else 6_000_000.0,
            credit_limit=3_500_000.0 if v43 else 6_000_000.0,
            debt_spread_extra=0.020 if v43 else 0.0,
            revolver_spread_extra=0.055 if v43 else 0.015,
            revolver_draw_fee=0.0020 if v43 else 0.0,
            monthly_gpu_contracts=800.0,
        ),
        rng=child_rng(),
        hedge_horizon_months=2.5,
        demand_elasticity=0.55,
        revenue_multiplier=0.95,
        base_hedge_ratio=0.44,
        fixed_opex_per_day=55_000.0 if v43 else 0.0,
        target_cash_floor=1_200_000.0 if v43 else 1_500_000.0,
    )
    lab_open.gen2_share_init, lab_open.gen2_share_end = 0.02, 0.35
    agents.append(lab_open)

    lab_vid = AILabAgent(
        agent_id="LAB_VIDEO",
        name="PixelSynth",
        persona=(
            "Multimodal & video-generation AI startup with lumpy training bursts, heavy storage/R&D burn, tight cash cushion, and costly venture credit (~16.5% APR). "
            "Sensitive to sudden multimodal demand waves and GPU delivery slips."
        ),
        init_futures_cash=2_400_000.0 if v43 else 3_800_000.0,
        physical=PhysicalLedger(
            operating_cash=3_800_000.0 if v43 else 6_500_000.0,
            credit_limit=4_000_000.0 if v43 else 7_000_000.0,
            debt_spread_extra=0.020 if v43 else 0.0,
            revolver_spread_extra=0.055 if v43 else 0.015,
            revolver_draw_fee=0.0020 if v43 else 0.0,
            monthly_gpu_contracts=880.0,
        ),
        rng=child_rng(),
        hedge_horizon_months=2.6,
        demand_elasticity=0.30,
        revenue_multiplier=1.05,
        base_hedge_ratio=0.58,
        fixed_opex_per_day=77_000.0 if v43 else 0.0,
        target_cash_floor=1_500_000.0 if v43 else 1_500_000.0,
    )
    lab_vid.gen2_share_init, lab_vid.gen2_share_end = 0.05, 0.55
    agents.append(lab_vid)

    # 3. Four Institutional Speculators (2 Macro Funds + 2 CTAs)
    agents.append(
        MacroFundAgent(
            agent_id="FUND_MACRO_A",
            name="Meridian Macro",
            persona=(
                "Discretionary-systematic global macro hedge fund. Synthesizes central-bank rates, copper/transformer supply, "
                "power-grid bottlenecks, packaging throughput, and AI breakthroughs to trade direction and native calendar spreads."
            ),
            init_futures_cash=16_000_000.0,
            rng=child_rng(),
            style="FUNDAMENTAL",
            max_leverage=2.4,
        )
    )
    agents.append(
        MacroFundAgent(
            agent_id="FUND_MACRO_B",
            name="Redwood Value",
            persona=(
                "Contrarian commodity & credit value fund. Fades overcrowded sentiment overshoots, harvests steep backwardation "
                "roll yield, and watches leveraged Neocloud refinancing stress."
            ),
            init_futures_cash=14_000_000.0,
            rng=child_rng(),
            style="VALUE",
            max_leverage=2.2,
        )
    )
    agents.append(
        CTAAgent(
            agent_id="CTA_TREND_FAST",
            name="Vortex CTA",
            persona="Fast systematic trend-following CTA (10/32-day crossover) with strict volatility targeting, dynamic stop-loss, and regime awareness.",
            init_futures_cash=5_500_000.0,
            rng=child_rng(),
            fast_win=10,
            slow_win=32,
            target_vol=0.22,
            max_leverage=2.4,
        )
    )
    agents.append(
        CTAAgent(
            agent_id="CTA_TREND_SLOW",
            name="Atlas CTA",
            persona="Medium-to-slow trend-following CTA (28/85-day momentum) capturing multi-quarter compute cycles while cutting chop drawdowns.",
            init_futures_cash=6_000_000.0,
            rng=child_rng(),
            fast_win=28,
            slow_win=85,
            target_vol=0.20,
            max_leverage=2.2,
        )
    )

    # 3b. v4 Predator / Squeeze Hunter
    if cfg.enable_cot_predator:
        agents.append(
            PredatorFundAgent(
                agent_id="PREDATOR_APEX",
                name="Viper Squeeze Fund",
                persona=(
                    "Predatory commodity & derivatives special-situations fund. Monitors lagged COT top-1/top-2 concentration, "
                    "M1 roll bottlenecks, and forced liquidation waves to engineer targeted near-month/calendar squeezes, then harvests post-liquidation exhaustion."
                ),
                init_futures_cash=14_000_000.0,
                rng=child_rng(),
                max_leverage=2.6,
                max_oi_share=0.18,
            )
        )

    # 4. Three Institutional Arbitrageurs
    agents.append(
        ArbitrageurAgent(
            agent_id="ARB_BASIS",
            name="Prism Basis Arb",
            init_futures_cash=24_000_000.0 if cfg.v4_mode else 18_000_000.0,
            rng=child_rng(),
            mode="CONVERGENCE",
            max_pos=1_800 if cfg.v4_mode else 1_100,
            entry_thresh=0.015,
            redemption_dd=0.45 if cfg.v4_mode else 0.30,
        )
    )
    agents.append(
        ArbitrageurAgent(
            agent_id="ARB_SPREAD_A",
            name="Lattice Spread Arb",
            init_futures_cash=14_000_000.0,
            rng=child_rng(),
            mode="SPREAD",
            max_pos=750,
            entry_thresh=0.012,
            redemption_dd=0.32,
        )
    )
    agents.append(
        ArbitrageurAgent(
            agent_id="ARB_SPREAD_B",
            name="Kestrel StatArb",
            init_futures_cash=8_000_000.0,
            rng=child_rng(),
            mode="SPREAD",
            max_pos=700,
            entry_thresh=0.009,
            redemption_dd=0.10,
        )
    )

    # 5. Three Competitive Market Makers
    agents.append(
        MarketMakerAgent(
            agent_id="MM_ALPHA",
            name="ApexMM",
            init_futures_cash=35_000_000.0,
            rng=child_rng(),
            base_half_spread_bps=22.0,
            inv_skew_gamma=0.00016,
            max_inv_per_tenor=180,
            quote_size_by_slot={"M1": 36, "M2": 32, "Q1": 28, "Q2": 22, "Q3": 18},
            vol_withdraw_thresh=0.95,
            toxicity_sensitivity=2.0,
            dd_retrench_thresh=0.055,
            dd_halt_thresh=0.10,
        )
    )
    agents.append(
        MarketMakerAgent(
            agent_id="MM_BETA",
            name="AgileFlow MM",
            init_futures_cash=24_000_000.0,
            rng=child_rng(),
            base_half_spread_bps=26.0,
            inv_skew_gamma=0.00022,
            max_inv_per_tenor=130,
            quote_size_by_slot={"M1": 28, "M2": 24, "Q1": 20, "Q2": 14, "Q3": 10},
            vol_withdraw_thresh=0.58,
            toxicity_sensitivity=3.0,
            dd_retrench_thresh=0.04,
            dd_halt_thresh=0.075,
        )
    )
    agents.append(
        MarketMakerAgent(
            agent_id="MM_GAMMA",
            name="FarCurve MM",
            init_futures_cash=28_000_000.0,
            rng=child_rng(),
            base_half_spread_bps=30.0,
            inv_skew_gamma=0.00016,
            max_inv_per_tenor=160,
            quote_size_by_slot={"M1": 16, "M2": 24, "Q1": 30, "Q2": 30, "Q3": 26},
            vol_withdraw_thresh=0.88,
            toxicity_sensitivity=2.2,
            dd_retrench_thresh=0.05,
            dd_halt_thresh=0.09,
        )
    )

    # 5b. v4 Slow-layer Crisis Risk Officers for MMs & Arbitrageurs
    if cfg.enable_crisis_officers:
        agents.append(
            CrisisRiskOfficerAgent(
                agent_id="RISK_MM_DESK",
                name="MM Crisis Risk Committee",
                persona=(
                    "Slow-layer electronic market-making Chief Risk Officer. Awakens only during volatility spikes, toxic order-flow "
                    "imbalances, liquidation cascades, or MM drawdown events to widen spreads, reduce quote sizes, or temporarily halt a toxic tenor."
                ),
                target_role=AgentRole.MARKET_MAKER,
                rng=child_rng(),
            )
        )
        agents.append(
            CrisisRiskOfficerAgent(
                agent_id="RISK_ARB_DESK",
                name="Arb Crisis Risk Committee",
                persona=(
                    "Slow-layer arbitrage Chief Risk Officer. Awakens only during extreme curve butterfly dislocations, liquidation cascades, "
                    "or Shleifer-Vishny LP redemption stress to throttle arbitrage gross sizing or pause broken tenors."
                ),
                target_role=AgentRole.ARBITRAGEUR,
                rng=child_rng(),
            )
        )

    # 6. Sixty Heterogeneous Retail Traders (v4 Behavioral Ecology OR v3 legacy)
    if cfg.enable_behavioral_retail:
        retail_list: List[BehavioralRetailAgent] = []
        idx_r = 0
        for arch, cnt in RETAIL_ARCHETYPES:
            for k in range(cnt):
                idx_r += 1
                cr = child_rng()
                cap = float(cr.uniform(22_000.0, 95_000.0))
                # Distribute across 4 endogenous viral onboarding cohorts (0=pioneer ~18, 1/2/3=viral waves ~14 each)
                cohort = 0 if (idx_r % 10 < 3) else (1 if (idx_r % 10 < 5) else (2 if (idx_r % 10 < 8) else 3))
                ra = BehavioralRetailAgent(f"RTL_{idx_r:02d}", cap, cr, archetype=arch, cohort_stage=cohort)
                retail_list.append(ra)
                agents.append(ra)
        # Wire sparse small-world social contagion graph (each retail follows 4 peers)
        r_ids = [r.agent_id for r in retail_list]
        for i, ra in enumerate(retail_list):
            nbrs = {r_ids[(i + 1) % len(r_ids)], r_ids[(i - 1) % len(r_ids)]}
            while len(nbrs) < 4:
                pick = r_ids[int(master.integers(0, len(r_ids)))]
                if pick != ra.agent_id:
                    nbrs.add(pick)
            ra.neighbor_ids = sorted(nbrs)
    else:
        subtypes = ["MOMENTUM"] * 25 + ["HYPE"] * 20 + ["CONTRARIAN"] * 15
        for i, st in enumerate(subtypes):
            cr = child_rng()
            cap = float(cr.uniform(22_000.0, 95_000.0))
            agents.append(RetailTraderAgent(f"RTL_{i + 1:02d}", cap, cr, subtype=st))

    # 6b. v4 Retail KOL LLM Narrators (3 distinct social opinion leaders)
    if cfg.enable_kol_llm:
        agents.extend([
            RetailKOLAgent(
                agent_id="KOL_AI_BULL",
                name="ComputeMaxi KOL",
                persona="High-reach techno-optimist social commentator who frames every workload release or grid constraint as a structural compute supercycle.",
                bias_style="AI_BULL",
                rng=child_rng(),
            ),
            RetailKOLAgent(
                agent_id="KOL_BUBBLE_BEAR",
                name="SkepticalMacro KOL",
                persona="High-reach bubble skeptic commentator who highlights efficiency leaps, hardware depreciation, API price wars, and leveraged operator risk.",
                bias_style="BUBBLE_BEAR",
                rng=child_rng(),
            ),
            RetailKOLAgent(
                agent_id="KOL_DEV_TECH",
                name="SystemsDev KOL",
                persona="Practitioner developer commentator focused on model serving efficiency, open-weight releases, and API token economics; often over-extrapolates near-term software tricks.",
                bias_style="DEV_INSIDER",
                rng=child_rng(),
            ),
        ])

    return agents


# Endogenous lifecycle onboarding cohorts (Stage 0 = Day 0 pioneers; Stage 1 = Institutional wave; Stage 2 = Mature/Predator wave)
_STAGE_1_IDS = {"NC_GIANT_LOW", "NC_SPEC_SMALL", "LAB_INFERENCE", "LAB_OPEN", "MM_GAMMA", "ARB_SPREAD_A", "CTA_TREND_FAST"}
_STAGE_2_IDS = {"FUND_MACRO_B", "CTA_TREND_SLOW", "ARB_SPREAD_B", "PREDATOR_APEX"}


class SimulationEngine:
    """Orchestrates the 2023-2026 CORTEX Track 2 multi-agent simulation (v3 + v4)."""

    def __init__(self, config: Optional[SimulationConfig] = None) -> None:
        source = config or SimulationConfig()
        self.config = replace(source, exchange_config=replace(source.exchange_config))
        if self.config.slices_per_day < 1:
            raise ValueError("slices_per_day must be >= 1")
        if self.config.exchange_config.settlement_avg_days < 1:
            raise ValueError("settlement_avg_days must be >= 1")
        if self.config.cot_period_days < 1 or self.config.cot_lag_days < 0:
            raise ValueError("Expected cot_period_days >= 1 and cot_lag_days >= 0")
        # Synchronize exchange config with v4 / v4.3 flags
        if self.config.enable_native_spreads and not self.config.exchange_config.enable_native_spreads:
            self.config.exchange_config.enable_native_spreads = True
        if self.config.enable_microstructure_v4 and not self.config.exchange_config.fast_ema:
            self.config.exchange_config.fast_ema = True
        if self.config.warehouse_collateral_mode != "none" and self.config.exchange_config.warehouse_collateral_mode == "none":
            self.config.exchange_config.warehouse_collateral_mode = self.config.warehouse_collateral_mode

        if self.config.listing_mode not in VALID_LISTING_MODES:
            raise ValueError(f"Invalid listing_mode: {self.config.listing_mode!r}")
        if self.config.warehouse_collateral_mode not in VALID_WAREHOUSE_MODES:
            raise ValueError(f"Invalid warehouse_collateral_mode: {self.config.warehouse_collateral_mode!r}")
        if self.config.cot_disclosure_mode not in VALID_COT_MODES:
            raise ValueError(f"Invalid cot_disclosure_mode: {self.config.cot_disclosure_mode!r}")
        if self.config.gpu_model_regime not in VALID_GPU_MODEL_REGIMES:
            raise ValueError(f"Invalid gpu_model_regime: {self.config.gpu_model_regime!r}")
        if self.config.index_governance not in VALID_INDEX_GOVERNANCE:
            raise ValueError(f"Invalid index_governance: {self.config.index_governance!r}")

        self.calendar = TradingCalendar(
            listing_mode=self.config.listing_mode,
            split_gpu_models=(self.config.gpu_model_regime == "split_single_model"),
        )
        if self.config.max_days is not None and not 1 <= self.config.max_days <= self.calendar.num_days:
            raise ValueError(f"max_days must be between 1 and {self.calendar.num_days}")
        self.events = build_event_catalog(self.calendar, scenario=self.config.scenario)
        self.world = PhysicalWorld(
            events=self.events,
            seed=self.config.seed,
            enable_capex_feedback=self.config.enable_capex_feedback,
            symmetric_index=self.config.symmetric_info,
            light_index_smoothing=self.config.enable_microstructure_v4,
            gpu_model_regime=self.config.gpu_model_regime,
            index_governance=self.config.index_governance,
            giant_market_share=self.config.giant_market_share,
        )
        self.info_bus = InfoBus(
            calendar=self.calendar,
            events=self.events,
            seed=self.config.seed + 101,
            symmetric=self.config.symmetric_info,
            enable_multihop=self.config.enable_multihop_info,
        )
        self.exchange = Exchange(self.calendar, config=self.config.exchange_config)
        self.agents = build_default_roster(self.config.seed, config=self.config)
        if not (0.0 < self.config.participation_floor <= 1.0):
            raise ValueError("participation_floor must be in (0, 1]")
        if self.config.participation_ramp_days < 0:
            raise ValueError("participation_ramp_days must be >= 0")

        for agent in self.agents:
            agent.participation_floor = self.config.participation_floor
            agent.participation_ramp_days = self.config.participation_ramp_days
            agent.v4_mode = self.config.v4_mode
            agent.v43_realism = self.config.v43_realism
            agent.enable_dfb_feedback = self.config.enable_capex_feedback
            agent.enable_native_spreads = self.config.enable_native_spreads
            agent.enable_microstructure_v4 = self.config.enable_microstructure_v4
            agent.gpu_model_regime = self.config.gpu_model_regime
            agent.warehouse_collateral_mode = self.config.warehouse_collateral_mode
            agent.enable_giant_manipulation = self.config.enable_giant_manipulation
            if agent.role in (AgentRole.MARKET_MAKER, AgentRole.ARBITRAGEUR):
                self.exchange.pos_limit_exempt_agents.add(agent.agent_id)

        self.agent_map: Dict[str, BaseAgent] = {a.agent_id: a for a in self.agents}
        self.role_by_agent: Dict[str, AgentRole] = {a.agent_id: a.role for a in self.agents}
        self.mm_agents = [a for a in self.agents if a.role is AgentRole.MARKET_MAKER]
        self.arb_agents = [a for a in self.agents if a.role is AgentRole.ARBITRAGEUR]
        self.hedger_agents = [a for a in self.agents if a.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB)]
        self.kol_agents = [a for a in self.agents if a.role is AgentRole.KOL]
        self.risk_officers = [a for a in self.agents if a.role is AgentRole.RISK_OFFICER]
        self.other_agents = [
            a for a in self.agents
            if a.role not in (AgentRole.MARKET_MAKER, AgentRole.ARBITRAGEUR, AgentRole.KOL, AgentRole.RISK_OFFICER)
        ]
        self.strategic_agents = [a for a in self.agents if a.is_strategic]

        base_oracle = self.config.oracle or RuleBasedOracle()
        self.recorder = (
            RecordingOracle(
                base_oracle, layout=getattr(base_oracle, "layout", "shared_day_first"),
                rationale_lang=getattr(base_oracle, "rationale_lang", "en"),
                mask_mode=getattr(base_oracle, "mask_mode", "none"),
            )
            if self.config.record_decisions
            else None
        )
        self.oracle: StrategicOracle = self.recorder if self.recorder is not None else base_oracle

        # Endogenous lifecycle setup: dormant late-stage agents start with 0 exchange cash and deposit on activation day!
        for a in self.agents:
            if self.config.enable_endogenous_lifecycle:
                dormant = (
                    a.agent_id in _STAGE_1_IDS
                    or a.agent_id in _STAGE_2_IDS
                    or (isinstance(a, BehavioralRetailAgent) and a.cohort_stage > 0)
                )
                if dormant:
                    a.active = False
                    a.onboarding_cash_usd = a.init_futures_cash
                    a.effective_init_capital = a.init_futures_cash
                    a.init_futures_cash = 0.0
            self.exchange.register_account(a.agent_id, a.init_futures_cash)
            self.info_bus.register_agent(a.agent_id, a.role)

        self.order_rng = np.random.default_rng(self.config.seed + 999)
        self._last_margin_warn: Dict[str, int] = {}
        self._last_crunch_warn: Dict[str, int] = {}
        self._last_predator_wake: int = -99
        self._last_stop_wake: Dict[str, int] = {}
        self._last_covenant_wake: Dict[str, int] = {}
        self._last_curve_wake: Dict[str, int] = {}
        self._stage1_unlocked: bool = not self.config.enable_endogenous_lifecycle
        self._stage2_unlocked: bool = not self.config.enable_endogenous_lifecycle
        self._retail_stage_unlocked: int = 3 if not self.config.enable_endogenous_lifecycle else 0
        self._lifecycle_events: List[Dict[str, Any]] = []
        self._cheap_talk_events: List[Dict[str, Any]] = []
        self._cot_queue: Deque[COTReport] = deque()
        self._latest_cot: Optional[COTReport] = None
        self._cot_published_history: Deque[Dict[str, Any]] = deque(maxlen=6)
        self._trajectory_hist: Deque[Dict[str, Any]] = deque(maxlen=90)
        self._recent_liq_tape: Deque[Dict[str, Any]] = deque(maxlen=12)
        self._institutional_rules_dict: Dict[str, Any] = self._build_institutional_rules_dict()
        if self.config.v43_realism:
            self._refresh_bona_fide_hedge_caps()
            self.exchange.intraday_margin_hook = self._intraday_margin_hook
            self.exchange.default_cure_hook = self._default_cure_hook

    def _refresh_bona_fide_hedge_caps(self) -> None:
        """Update CME-style spot-month bona-fide physical hedge caps (strictly 1-sided in verified physical direction)."""
        if not self.config.v43_realism:
            return
        for a in self.hedger_agents:
            if a.physical is None or not a.active or a.physical.is_insolvent:
                self.exchange.bona_fide_hedge_caps.pop(a.agent_id, None)
                continue
            if a.role is AgentRole.AI_LAB:
                cap = max(160, int(round(a.physical.monthly_gpu_contracts * 0.45)))
                self.exchange.bona_fide_hedge_caps[a.agent_id] = (Side.BUY, cap)
            elif a.role is AgentRole.NEOCLOUD:
                res_sh = float(getattr(a, "reserved_share", 0.25))
                cap = max(160, int(round(a.physical.monthly_gpu_contracts * (1.0 - res_sh) * 0.45)))
                self.exchange.bona_fide_hedge_caps[a.agent_id] = (Side.SELL, cap)

    def _intraday_margin_hook(self, agent_id: str) -> float:
        ag = self.agent_map.get(agent_id)
        if ag is not None and ag.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB) and hasattr(ag, "emergency_intraday_margin_transfer"):
            return float(ag.emergency_intraday_margin_transfer(self.exchange))  # type: ignore[attr-defined]
        return 0.0

    def _default_cure_hook(self, agent_id: str, deficit_micro: int) -> int:
        """Require corporate clearing member to cure negative variation-margin wallet balance before tapping mutualized IF."""
        if deficit_micro <= 0:
            return 0
        ag = self.agent_map.get(agent_id)
        if ag is None or ag.physical is None or ag.physical.is_insolvent:
            return 0
        allow_repo = bool(ag.role is AgentRole.NEOCLOUD and hasattr(ag, "_use_vm_repo") and ag._use_vm_repo())  # type: ignore[attr-defined]
        need_usd = (deficit_micro / SCALE) + 1.0
        got_usd = ag.physical.pull_cash(need_usd, allow_warehouse_repo=allow_repo)
        cure_micro = min(deficit_micro, max(0, usd_to_micro(got_usd)))
        if cure_micro > 0:
            self.exchange.deposit(agent_id, cure_micro)
            ag.physical.cum_margin_injected += cure_micro / SCALE
        if self.exchange.equity(agent_id) < 0:
            ag.physical.is_insolvent = True
            ag.physical.distressed = True
        return cure_micro

    def _build_institutional_rules_dict(self) -> Dict[str, Any]:
        return {
            "dfb_feedback_active": bool(self.config.enable_capex_feedback),
            "listing_mode": self.config.listing_mode,
            "active_contracts_count": len(self.calendar.slot_names),
            "warehouse_collateral_mode": self.config.warehouse_collateral_mode,
            "warehouse_im_offset": self.config.exchange_config.warehouse_im_offset if self.config.warehouse_collateral_mode != "none" else 0.0,
            "cot_disclosure_mode": self.config.cot_disclosure_mode,
            "cot_lag_days": self.config.cot_lag_days,
            "cot_period_days": self.config.cot_period_days,
            "gpu_model_regime": self.config.gpu_model_regime,
            "index_governance": self.config.index_governance,
            "settlement_avg_days": self.config.exchange_config.settlement_avg_days,
            "m1_expiry_pos_limit_share": self.config.exchange_config.m1_expiry_pos_limit_share,
            "enable_giant_manipulation": bool(self.config.enable_giant_manipulation),
        }

    def _sampled_trajectory(self) -> List[Dict[str, Any]]:
        if not self._trajectory_hist:
            return []
        hist = list(self._trajectory_hist)
        n = len(hist)
        if n <= 12:
            return hist
        # Sample ~12 evenly spaced checkpoints plus recent 3 sessions for sharp tactical context
        idxs = sorted({
            0, n // 6, n // 3, n // 2, (2 * n) // 3,
            max(0, n - 21), max(0, n - 14), max(0, n - 10),
            max(0, n - 5), max(0, n - 3), max(0, n - 2), n - 1,
        })
        return [hist[i] for i in idxs if 0 <= i < n]

    def _update_warehouse_collateral_pledges(self, spot_ref: float) -> None:
        """Update verified compute warehouse-receipt capacity pledges & secured VM repo ceilings for solvent Neoclouds."""
        if self.config.v43_realism:
            self._refresh_bona_fide_hedge_caps()
        wh_mode = self.config.warehouse_collateral_mode
        if wh_mode == "none":
            self.exchange.pledged_short_contracts.clear()
            return
        pledge_share = 0.85 if wh_mode == "loose_no_haircut" else 0.65
        repo_ltv = 0.85 if wh_mode == "loose_no_haircut" else 0.55
        for a in self.hedger_agents:
            if a.role is not AgentRole.NEOCLOUD or a.physical is None:
                continue
            if not a.active or a.physical.is_insolvent or self.exchange.accounts[a.agent_id].is_bankrupt:
                self.exchange.pledged_short_contracts[a.agent_id] = 0
                a.physical.warehouse_repo_limit = 0.0
                continue
            res_sh = float(getattr(a, "reserved_share", 0.25))
            hor_m = float(getattr(a, "hedge_horizon_months", 3.0))
            unres_fwd = a.physical.monthly_gpu_contracts * (1.0 - res_sh) * hor_m
            pledged_c = int(round(unres_fwd * pledge_share))
            self.exchange.pledged_short_contracts[a.agent_id] = pledged_c
            if wh_mode in ("im_plus_vm_repo", "loose_no_haircut"):
                # Secured VM repo ceiling backed by forward hedged physical compute receivables
                a.physical.warehouse_repo_limit = pledged_c * max(1.5, spot_ref) * 1_000.0 * 0.35 * repo_ltv
            else:
                a.physical.warehouse_repo_limit = 0.0

    def _activate_agent(self, a: BaseAgent, day_idx: int, reason: str) -> None:
        if a.active:
            return
        a.active = True
        a.onboard_day = day_idx
        if a.onboarding_cash_usd > 0.0:
            self.exchange.deposit(a.agent_id, usd_to_micro(a.onboarding_cash_usd))
            a.peak_equity_usd = a.onboarding_cash_usd
            a._last_wakeup_eq = a.onboarding_cash_usd
            a._since_wakeup_min_eq = a.onboarding_cash_usd
        self._lifecycle_events.append({
            "day_idx": day_idx,
            "date": self.calendar.date_str(day_idx),
            "event": "ONBOARD",
            "agent_id": a.agent_id,
            "role": a.role.value,
            "reason": reason,
        })

    def _check_endogenous_onboarding(
        self,
        day_idx: int,
        avg_vol_10d: float,
        last_oi: int,
        rvol: float,
        spot_ret_20d: float,
        today_max_sev: float,
    ) -> None:
        if not self.config.enable_endogenous_lifecycle:
            return
        # Stage 1 (Institutional Wave): requires genuine cold-start period (>=30d) + sustained liquidity
        if not self._stage1_unlocked and (
            (day_idx >= 30 and (avg_vol_10d >= 450.0 or last_oi >= 2_500)) or day_idx >= 75
        ):
            self._stage1_unlocked = True
            for aid in sorted(_STAGE_1_IDS):
                if aid in self.agent_map:
                    self._activate_agent(self.agent_map[aid], day_idx, f"stage1_liq(vol={avg_vol_10d:.0f},oi={last_oi})")

        # Stage 2 (Mature / Predator / StatArb Wave): requires established market depth (>=85d)
        if self._stage1_unlocked and not self._stage2_unlocked and (
            (day_idx >= 85 and (avg_vol_10d >= 900.0 or last_oi >= 4_500 or rvol >= 0.34)) or day_idx >= 150
        ):
            self._stage2_unlocked = True
            for aid in sorted(_STAGE_2_IDS):
                if aid in self.agent_map:
                    self._activate_agent(self.agent_map[aid], day_idx, f"stage2_mature(vol={avg_vol_10d:.0f},oi={last_oi})")

        # Viral retail waves unlock after major shocks or big 20d trends (with safety day fallbacks)
        if self._retail_stage_unlocked < 3:
            next_stage = self._retail_stage_unlocked + 1
            viral_hit = (today_max_sev >= 0.74) or (abs(spot_ret_20d) >= 0.14)
            min_day = {1: 25, 2: 115, 3: 240}[next_stage]
            fallback_day = {1: 60, 2: 185, 3: 360}[next_stage]
            if (day_idx >= min_day and viral_hit) or day_idx >= fallback_day:
                self._retail_stage_unlocked = next_stage
                for a in self.agents:
                    if isinstance(a, BehavioralRetailAgent) and a.cohort_stage == next_stage:
                        self._activate_agent(a, day_idx, f"retail_viral_wave_{next_stage}")

    def _init_price_for_new_contract(self, sym: str, day_idx: int, spot_idx: float, gen1_idx: float = 0.0, gen2_idx: float = 0.0) -> int:
        spec = self.calendar.contracts[sym]
        ref_spot = spot_idx
        if spec.asset_class == "GEN1" and gen1_idx > 0:
            ref_spot = gen1_idx
        elif spec.asset_class == "GEN2" and gen2_idx > 0:
            ref_spot = gen2_idx
        same_cls_books = [
            (self.calendar.dte(s, day_idx), b.mark_price / SCALE)
            for s, b in self.exchange.books.items()
            if self.calendar.contracts[s].asset_class == spec.asset_class
        ]
        if day_idx == 0 or not same_cls_books:
            d_new = max(1, self.calendar.dte(sym, day_idx))
            # Gentle structural curve initialization (~ -0.025 per quarter)
            mult = max(0.86, min(1.02, 1.0 - 0.00028 * max(0, d_new - 15)))
            return max(TICK_SIZE * 50, round_to_tick(usd_to_micro(ref_spot * mult), TICK_SIZE))
        pts = sorted(same_cls_books)
        d_new = self.calendar.dte(sym, day_idx)
        if d_new <= pts[0][0]:
            p = pts[0][1]
        elif d_new >= pts[-1][0]:
            if len(pts) >= 2:
                slope = (pts[-1][1] - pts[-2][1]) / max(1, pts[-1][0] - pts[-2][0])
                p = pts[-1][1] + max(-0.004, min(0.004, slope)) * (d_new - pts[-1][0]) * 0.55
            else:
                p = pts[-1][1]
        else:
            p = ref_spot
            for i in range(len(pts) - 1):
                if pts[i][0] <= d_new <= pts[i + 1][0]:
                    w = (d_new - pts[i][0]) / max(1, pts[i + 1][0] - pts[i][0])
                    p = pts[i][1] * (1.0 - w) + pts[i + 1][1] * w
                    break
        return max(TICK_SIZE * 50, round_to_tick(usd_to_micro(p), TICK_SIZE))

    def _dispatch_wakeup_batch(
        self,
        day_idx: int,
        snap,
        pending: List[tuple[BaseAgent, WakeupReason, Any, Dict[str, Any]]],
    ) -> None:
        if not pending:
            return
        date_str = self.calendar.date_str(day_idx)
        if len(pending) > 1 and hasattr(self.oracle, "batch_decide"):
            raw_directives = self.oracle.batch_decide([ctx for _, _, ctx, _ in pending])  # type: ignore[attr-defined]
        else:
            raw_directives = [self.oracle.decide(ctx) for _, _, ctx, _ in pending]

        if len(raw_directives) != len(pending):
            raise ValueError(f"Oracle returned {len(raw_directives)} decisions for {len(pending)} requests")
        for (a, reason, _, attrib), raw_d in zip(pending, raw_directives):
            is_hedger = a.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB)
            directive = raw_d.sanitized(is_hedger=is_hedger)
            # In strict No-DFB mode, physically zero out capex_adjustment & demand_adjustment
            if not self.config.enable_capex_feedback:
                directive.capex_adjustment = 0.0
                directive.demand_adjustment = 0.0
            a.directive = directive
            a.wakeup_count += 1
            a.inbox_since_wakeup.clear()

            if isinstance(a, CrisisRiskOfficerAgent):
                a.apply_new_directive(day_idx, directive)
            elif isinstance(a, RetailKOLAgent):
                a.last_broadcast_day = day_idx
                if directive.kol_signal:
                    self.info_bus.update_kol_sentiment(
                        float(directive.kol_signal.get("sentiment_call", 0.0)),
                        float(directive.kol_signal.get("virality", 0.4)),
                        str(directive.kol_signal.get("target_slot", "M1")),
                    )
            elif self.config.enable_cheap_talk and directive.public_statement and a.role in (AgentRole.NEOCLOUD, AgentRole.AI_LAB, AgentRole.PREDATOR):
                if day_idx - a.last_cheap_talk_day >= 22:
                    st = self.info_bus.publish_cheap_talk(
                        day_idx=day_idx,
                        speaker_id=a.agent_id,
                        speaker_role=a.role,
                        stance=str(directive.public_statement.get("stance", "NONE")),
                        intensity=float(directive.public_statement.get("intensity", 0.5)),
                        credibility=a.public_credibility,
                        spot_now=snap.spot_index,
                    )
                    if st is not None:
                        a.last_cheap_talk_day = day_idx
                        self._cheap_talk_events.append({"agent_id": a.agent_id, **st})

            a.record_wakeup_completed(day_idx, date_str, reason.value, directive, self.exchange, snap, attrib)

    def _evaluate_premarket_news_wakeups(self, day_idx: int, snap) -> Set[str]:
        """v4 causal pre-market wakeups: fire ONLY when >=2 agents receive major shock (>=0.80) so we avoid 1-agent wave splits!"""
        if not self.config.enable_microstructure_v4:
            return set()
        candidates: List[tuple[BaseAgent, WakeupReason]] = []
        for a in self.strategic_agents:
            if not a.active or a.role is AgentRole.RISK_OFFICER:
                continue
            if a.role is not AgentRole.KOL and (
                self.exchange.accounts[a.agent_id].is_bankrupt or (a.physical is not None and a.physical.is_insolvent)
            ):
                continue
            if a.role is AgentRole.KOL:
                assert isinstance(a, RetailKOLAgent)
                if day_idx - a.last_broadcast_day >= 18 and any(ev.severity >= 0.80 for ev in a.inbox_today):
                    candidates.append((a, WakeupReason.KOL_BROADCAST))
            elif any(ev.severity >= 0.80 for ev in a.inbox_today):
                candidates.append((a, WakeupReason.MAJOR_NEWS))
        # Batch threshold >= 2 avoids creating tiny single-agent pre-market waves (cuts wall-clock ~1.5h at 9 conc!)
        if len(candidates) < 2:
            return set()
        pending: List[tuple[BaseAgent, WakeupReason, Any, Dict[str, Any]]] = []
        woke_ids: Set[str] = set()
        traj = self._sampled_trajectory() if self.config.v43_realism else []
        cot_h = list(self._cot_published_history) if self.config.v43_realism else []
        rules = self._institutional_rules_dict if self.config.v43_realism else {}
        liqs_t = list(self._recent_liq_tape) if self.config.v43_realism else []
        for a, reason in candidates:
            ctx = a._build_strategy_context(
                self.exchange, snap, reason,
                market_trajectory=traj, cot_history=cot_h,
                institutional_rules=rules, recent_liq_tape=liqs_t,
            )
            pending.append((a, reason, ctx, dict(ctx.pnl_attribution)))
            woke_ids.add(a.agent_id)
        self._dispatch_wakeup_batch(day_idx, snap, pending)
        return woke_ids

    def _evaluate_wakeups(
        self,
        day_idx: int,
        snap,
        covenant_alerts: Set[str],
        day_liqs: int,
        day_liq_qty: int,
        bfly_q1: float,
        basis_m1: float = 0.0,
        premarket_woke: Optional[Set[str]] = None,
    ) -> None:
        date_str = self.calendar.date_str(day_idx)
        forced_dates = self.config.forced_wakeup_dates or set()
        forced_agents = self.config.forced_wakeup_agents
        already_woke = premarket_woke or set()
        pending: List[tuple[BaseAgent, WakeupReason, Any, Dict[str, Any]]] = []
        cot = self._latest_cot
        is_cot_pub_day = bool(cot is not None and cot.publish_day == day_idx)

        for a in self.strategic_agents:
            if not a.active:
                continue
            if a.role not in (AgentRole.KOL, AgentRole.RISK_OFFICER) and (
                self.exchange.accounts[a.agent_id].is_bankrupt or (a.physical is not None and a.physical.is_insolvent)
            ):
                continue
            reason: Optional[WakeupReason] = None
            is_forced = date_str in forced_dates and (forced_agents is None or a.agent_id in forced_agents)
            if is_forced:
                reason = WakeupReason.MAJOR_NEWS if a.inbox_since_wakeup else WakeupReason.MONTHLY_REVIEW
            elif a.role is AgentRole.RISK_OFFICER:
                assert isinstance(a, CrisisRiskOfficerAgent)
                if day_idx - a.last_crisis_wakeup_day >= 30:
                    if a.target_role is AgentRole.MARKET_MAKER:
                        mm_dd = min(
                            ((self.exchange.equity(m.agent_id) / SCALE - m.peak_equity_usd) / max(1.0, m.peak_equity_usd))
                            for m in self.mm_agents if m.active
                        )
                        basis_crisis = abs(basis_m1) > max(0.85, snap.spot_index * 0.22)
                        if snap.realized_vol_20d > 0.58 or mm_dd < -0.05 or snap.recent_liquidations_5d >= 5 or basis_crisis:
                            reason = WakeupReason.CRISIS_RISK_ALERT
                    else:
                        arb_dd = min(
                            ((self.exchange.equity(ar.agent_id) / SCALE - ar.peak_equity_usd) / max(1.0, ar.peak_equity_usd))
                            for ar in self.arb_agents if ar.active
                        )
                        if abs(bfly_q1) > 0.35 or arb_dd < -0.09 or snap.recent_liquidations_5d >= 6:
                            reason = WakeupReason.CRISIS_RISK_ALERT
            elif a.role is AgentRole.KOL:
                assert isinstance(a, RetailKOLAgent)
                if a.agent_id not in already_woke and day_idx - a.last_broadcast_day >= 15:
                    if self.calendar.is_month_review(day_idx) and (day_idx // 21) % 2 == 0:
                        reason = WakeupReason.KOL_BROADCAST
                    elif not self.config.enable_microstructure_v4 and any(
                        ev.severity >= 0.72 or ev.category in (EventCategory.NOISE_RUMOR, EventCategory.PARTICIPANT_STATEMENT)
                        for ev in a.inbox_today
                    ):
                        reason = WakeupReason.KOL_BROADCAST
            else:
                if a.agent_id in covenant_alerts and day_idx - self._last_covenant_wake.get(a.agent_id, -99) >= 12:
                    reason = WakeupReason.COVENANT_STRESS
                    self._last_covenant_wake[a.agent_id] = day_idx
                if reason is None and a._stop_loss_triggered_today and day_idx - self._last_stop_wake.get(a.agent_id, -99) >= 12:
                    reason = WakeupReason.STOP_LOSS_TRIGGERED
                    self._last_stop_wake[a.agent_id] = day_idx
                if reason is None:
                    eq = self.exchange.equity(a.agent_id)
                    im, mm = self.exchange.position_margins(a.agent_id)
                    if im > 0 and (im > eq * 0.72 or (eq - mm) < eq * 0.25):
                        cd_mw = 12 if self.config.v4_mode else 4
                        if day_idx - self._last_margin_warn.get(a.agent_id, -99) >= cd_mw:
                            reason = WakeupReason.MARGIN_WARNING
                            self._last_margin_warn[a.agent_id] = day_idx
                if reason is None and a.role is AgentRole.PREDATOR and cot is not None:
                    if day_idx - self._last_predator_wake >= (8 if self.config.cot_disclosure_mode == "realtime" else 12):
                        has_conc = (cot.top1_short_share_near >= 0.0)
                        if is_cot_pub_day and has_conc and (cot.top1_short_share_near >= 0.34 or cot.top1_long_share_near >= 0.34):
                            reason = WakeupReason.COT_CROWDING
                            self._last_predator_wake = day_idx
                        elif day_liqs >= 2 or day_liq_qty >= 40:
                            reason = WakeupReason.LIQUIDATION_SHOCK
                            self._last_predator_wake = day_idx
                if reason is None and self.config.v43_realism and a.role in (AgentRole.MACRO_FUND, AgentRole.PREDATOR) and abs(bfly_q1) > 0.45:
                    if day_idx - self._last_curve_wake.get(a.agent_id, -99) >= 12:
                        reason = WakeupReason.CURVE_DISLOCATION
                        self._last_curve_wake[a.agent_id] = day_idx
                if reason is None and a.role is AgentRole.AI_LAB and a.crunch_spread_est is not None and a.crunch_spread_est < -0.15:
                    if day_idx - self._last_crunch_warn.get(a.agent_id, -99) >= 14:
                        reason = WakeupReason.CRUNCH_STRESS
                        self._last_crunch_warn[a.agent_id] = day_idx
                if reason is None and a.agent_id not in already_woke and any(ev.severity >= 0.74 for ev in a.inbox_today):
                    reason = WakeupReason.MAJOR_NEWS
                if reason is None and a.agent_id not in already_woke and self.calendar.is_month_review(day_idx):
                    if self.config.v4_mode and (day_idx > 0) and ((day_idx // 21) % 3 == 0):
                        reason = WakeupReason.QUARTERLY_REFLECTION
                    else:
                        reason = WakeupReason.MONTHLY_REVIEW

            a._stop_loss_triggered_today = False
            if reason is not None:
                ctx = a._build_strategy_context(
                    self.exchange, snap, reason,
                    market_trajectory=self._sampled_trajectory() if self.config.v43_realism else [],
                    cot_history=list(self._cot_published_history) if self.config.v43_realism else [],
                    institutional_rules=self._institutional_rules_dict if self.config.v43_realism else {},
                    recent_liq_tape=list(self._recent_liq_tape) if self.config.v43_realism else [],
                )
                pending.append((a, reason, ctx, dict(ctx.pnl_attribution)))

        self._dispatch_wakeup_batch(day_idx, snap, pending)

    def run(self) -> SimulationResult:
        import time
        t0 = time.perf_counter()

        daily_rows: List[Dict[str, Any]] = []
        m1_ret_hist: Deque[Optional[float]] = deque(maxlen=20 if self.config.v4_mode else 25)
        vol_10d_hist: Deque[int] = deque(maxlen=10)
        liq_5d_hist: Deque[tuple[int, int]] = deque(maxlen=5)
        prev_m1_usd: Optional[float] = None
        prev_m1_sym: Optional[str] = None
        prev_fut_eq: Dict[str, float] = {a.agent_id: a.init_futures_cash for a in self.agents}
        prev_net_dep: Dict[str, float] = {a.agent_id: 0.0 for a in self.agents}
        max_abs_err = 0
        total_trades = 0
        last_total_oi = 0
        mm_ids = {a.agent_id for a in self.mm_agents}
        protected_liq_ids = set() if self.config.v4_mode else mm_ids

        total_days = self.config.max_days or self.calendar.num_days
        expected_books = len(self.calendar.slot_names)
        # Canonical 5-slot proxy mapping for daily_df & analytics across classic_5, sparse_24m, dense_monthly, and split_model
        def _canonical_slot_for(bare: str, s2sym_map: Dict[str, str]) -> str:
            if bare in s2sym_map:
                return bare
            if f"G1_{bare}" in s2sym_map:
                return f"G1_{bare}"
            dense_map = {"M1": "M1", "M2": "M2", "Q1": "M4", "Q2": "M7", "Q3": "M10"}
            if dense_map.get(bare) in s2sym_map:
                return dense_map[bare]
            if f"G1_{dense_map.get(bare, bare)}" in s2sym_map:
                return f"G1_{dense_map.get(bare, bare)}"
            return self.calendar.slot_names[0]

        for day_idx in range(total_days):
            self.exchange.day_idx = day_idx
            date_str = self.calendar.date_str(day_idx)

            # 0. Publish any lagged COT reports due today (strictly causal!)
            while self._cot_queue and self._cot_queue[0].publish_day <= day_idx:
                self._latest_cot = self._cot_queue.popleft()
                self._cot_published_history.append(self._latest_cot.to_compact_dict())

            # 1. Step physical world (with damped v4 D_FB CapEx + Demand + Credit + Giant manipulation)
            far_usd = None
            avg_capex = 0.0
            avg_demand = 0.0
            distress_frac = 0.0
            giant_skew = 0.0
            giant_withhold = 0.0
            if self.config.enable_giant_manipulation:
                g_ag = self.agent_map.get("NC_GIANT_LOW")
                if g_ag is not None and g_ag.active and g_ag.directive.giant_action:
                    # Tactical "punching the close" window: due to 1-day spot_index lag, day t bench feeds day t+1 spot_index,
                    # so settlement manipulation operates on 1 <= DTE <= settlement_avg_days + 1 (0 on DTE==0 prevents post-expiry leak!)
                    cur_s2sym, _ = self.calendar.slot_map(day_idx)
                    m1_dte_now = self.calendar.dte(cur_s2sym[_canonical_slot_for("M1", cur_s2sym)], day_idx)
                    win_dte = self.config.exchange_config.settlement_avg_days + 1
                    if 1 <= m1_dte_now <= win_dte:
                        giant_skew = float(g_ag.directive.giant_action.get("spot_quote_skew", 0.0))
                        giant_withhold = float(g_ag.directive.giant_action.get("capacity_withholding", 0.0))

            if self.config.enable_futures and self.config.enable_capex_feedback and day_idx > 0:
                prev_s2sym, _ = self.calendar.slot_map(day_idx - 1)
                q2_slot = _canonical_slot_for("Q2", prev_s2sym)
                q2_sym = prev_s2sym[q2_slot]
                if q2_sym in self.exchange.books:
                    far_usd = self.exchange.books[q2_sym].mark_price / SCALE
                ncs = [a for a in self.strategic_agents if a.role is AgentRole.NEOCLOUD and a.active]
                labs = [a for a in self.strategic_agents if a.role is AgentRole.AI_LAB and a.active]
                avg_capex = float(np.mean([a.directive.capex_adjustment for a in ncs])) if ncs else 0.0
                avg_demand = float(np.mean([a.directive.demand_adjustment for a in labs])) if labs else 0.0
                distress_frac = float(np.mean([1.0 if (a.physical and a.physical.distressed) else 0.0 for a in ncs])) if ncs else 0.0

            pstate = self.world.step(
                day_idx,
                far_futures_usd=far_usd,
                avg_capex_adj=avg_capex,
                avg_demand_adj=avg_demand,
                neocloud_distress_frac=distress_frac,
                v4_feedback=self.config.v4_mode,
                giant_quote_skew=giant_skew,
                giant_withhold_frac=giant_withhold,
            )

            # 1b. Evaluate 15-day-old cheap talk reputation truthfully against realized spot
            if self.config.enable_cheap_talk:
                self.info_bus.evaluate_cheap_talk_reputation(day_idx, pstate.spot_true, self.agent_map)

            # 2. List newly active contracts, sync native calendar spread books & update warehouse collateral pledges
            if self.config.enable_futures:
                for sym in self.calendar.listed_on_day.get(day_idx, ()):
                    init_p = self._init_price_for_new_contract(
                        sym, day_idx, pstate.spot_index, pstate.gen1_spot_index, pstate.gen2_spot_norm_index,
                    )
                    self.exchange.list_contract(self.calendar.contracts[sym], init_p)
                self.exchange.sync_spread_books(day_idx)
                self.exchange.reset_daily_stats()
                assert len(self.exchange.books) == expected_books, (
                    f"Expected {expected_books} active books on {date_str}, got {len(self.exchange.books)}"
                )
                self._update_warehouse_collateral_pledges(pstate.spot_index)

            # 3. Deliver asymmetric delayed / multi-hop events via InfoBus
            last_ret = (m1_ret_hist[-1] or 0.0) if m1_ret_hist else 0.0
            day_inbox = self.info_bus.deliver_day(day_idx, m1_ret_1d=last_ret)
            today_max_sev = 0.0
            for a in self.agents:
                evs = day_inbox.get(a.agent_id, [])
                if evs:
                    today_max_sev = max(today_max_sev, max(e.severity for e in evs))
                a.receive_events(evs)

            observed = [x for x in m1_ret_hist if x is not None]
            rvol = float(np.std(observed) * np.sqrt(252.0)) if len(observed) >= 10 else 0.30
            rvol = max(0.10, min(2.0, rvol))
            spot_hist = self.world.spot_index_history[-70:]
            spot_r20 = (pstate.spot_index / spot_hist[-21] - 1.0) if len(spot_hist) >= 21 else 0.0

            # 3b. Endogenous lifecycle onboarding check
            if self.config.enable_futures and self.config.enable_endogenous_lifecycle:
                avg_v10 = float(np.mean(vol_10d_hist)) if vol_10d_hist else 0.0
                self._check_endogenous_onboarding(day_idx, avg_v10, last_total_oi, rvol, spot_r20, today_max_sev)
                for a in self.agents:
                    if a.onboard_day == day_idx and a.active and a.onboarding_cash_usd > 0.0 and a.init_futures_cash == 0.0:
                        prev_fut_eq[a.agent_id] = self.exchange.equity(a.agent_id) / SCALE
                        prev_net_dep[a.agent_id] = self.exchange.accounts[a.agent_id].net_deposits / SCALE
                self._update_warehouse_collateral_pledges(pstate.spot_index)

            # 3c. Apply active Crisis Risk Officer overrides to MMs & Arbitrageurs
            if self.config.enable_crisis_officers:
                for ro in self.risk_officers:
                    assert isinstance(ro, CrisisRiskOfficerAgent)
                    ov = ro.active_override(day_idx, self.calendar.slot_names)
                    if ro.target_role is AgentRole.MARKET_MAKER:
                        for m in self.mm_agents:
                            m.current_override = ov  # type: ignore[attr-defined]
                    else:
                        for ar in self.arb_agents:
                            ar.current_override = ov  # type: ignore[attr-defined]

            rec_liqs_5d = sum(x[0] for x in liq_5d_hist)
            rec_liq_qty_5d = sum(x[1] for x in liq_5d_hist)
            day_liqs = 0
            day_liq_qty = 0
            trades_before = self.exchange._next_trade_id
            spread_vol_before = self.exchange.total_spread_volume
            implied_before = self.exchange.implied_spread_volume
            checked_before = self.exchange.checked_spread_orders
            filled_before = self.exchange.filled_spread_orders
            pos_lim_rej_before = self.exchange.pos_limit_rejections

            def _make_snap(sl_idx: int, l5: int, lq5: int):
                return self.exchange.build_snapshot(
                    day_idx, sl_idx, pstate.spot_index, spot_hist, rvol,
                    self.info_bus.public_fed_rate, self.info_bus.retail_sentiment,
                    cot_report=self._latest_cot,
                    recent_liquidations_5d=l5,
                    recent_liq_contracts_5d=lq5,
                    kol_sentiment=self.info_bus.kol_sentiment,
                    kol_target_slot=self.info_bus.kol_target_slot,
                    public_statements=self.info_bus.recent_public_statements,
                    gen1_spot_index=pstate.gen1_spot_index,
                    gen2_spot_norm_index=pstate.gen2_spot_norm_index,
                    gen2_perf_ratio=pstate.gen2_perf_ratio,
                    gen2_market_share=pstate.gen2_share,
                    credit_spread_public=pstate.credit_spread,
                )

            # 3d. v4 Causal Pre-Market News / Early-Signal Wakeups
            premarket_woke: Set[str] = set()
            if self.config.enable_futures and self.config.enable_microstructure_v4 and len(self.exchange.books) == expected_books:
                pm_snap = _make_snap(0, rec_liqs_5d, rec_liq_qty_5d)
                premarket_woke = self._evaluate_premarket_news_wakeups(day_idx, pm_snap)

            # 4. Intraday trading slices
            after_mm = before_arb = None
            front_slot_name = self.calendar.slot_names[0]
            if self.config.enable_futures:
                if self.config.v4_mode:
                    self.exchange.cancel_all_resting_orders()
                for s_idx in range(self.config.slices_per_day):
                    self.exchange.slice_idx = s_idx
                    snap = _make_snap(s_idx, rec_liqs_5d, rec_liq_qty_5d)
                    for mm in self.mm_agents:
                        mm.act(self.exchange, snap)

                    order_idx = self.order_rng.permutation(len(self.other_agents))
                    snap = _make_snap(s_idx, rec_liqs_5d, rec_liq_qty_5d)
                    if s_idx == self.config.slices_per_day - 1:
                        after_mm = snap.contracts[snap.slot_to_symbol[front_slot_name]]
                    peer_stances = {
                        a.agent_id: a.last_stance
                        for a in self.other_agents
                        if isinstance(a, BehavioralRetailAgent) and a.active
                    }
                    for idx in order_idx:
                        ag = self.other_agents[int(idx)]
                        if not ag.active:
                            continue
                        if isinstance(ag, BehavioralRetailAgent):
                            ag.act_with_network(self.exchange, snap, peer_stances)
                        else:
                            ag.act(self.exchange, snap)

                    snap = _make_snap(s_idx, rec_liqs_5d, rec_liq_qty_5d)
                    if s_idx == self.config.slices_per_day - 1:
                        before_arb = snap.contracts[snap.slot_to_symbol[front_slot_name]]
                    for arb in self.arb_agents:
                        if arb.active:
                            arb.act(self.exchange, snap)

                    # v4.3 P1 FIX: Conditional closing passive replenishment on the final slice for empty sides
                    if self.config.v43_realism and s_idx == self.config.slices_per_day - 1:
                        rep_snap = _make_snap(s_idx, rec_liqs_5d, rec_liq_qty_5d)
                        for mm in self.mm_agents:
                            if isinstance(mm, MarketMakerAgent):
                                mm.replenish_closing_quotes(self.exchange, rep_snap)

                    self.exchange.refresh_all_mark_prices()
                    if self.config.v4_mode:
                        for h in self.hedger_agents:
                            h.emergency_intraday_margin_transfer(self.exchange)

                    liq_evs = self.exchange.check_liquidations(protected_agents=protected_liq_ids)
                    for le in liq_evs:
                        day_liqs += 1
                        day_liq_qty += le.contracts_closed
                        ag = self.agent_map.get(le.agent_id)
                        if ag is not None:
                            ag._since_wakeup_liqs += 1
                        self._recent_liq_tape.append({
                            "sess": day_idx,
                            "role": self.role_by_agent[le.agent_id].value,
                            "qty": le.contracts_closed,
                        })

                self.exchange.end_of_day_mtm()

            day_trades = self.exchange._next_trade_id - trades_before
            day_spread_vol = self.exchange.total_spread_volume - spread_vol_before

            # 6. Capture curve snapshot before expiring M1 is deleted
            s2sym, _ = self.calendar.slot_map(day_idx)
            m1_actual_slot = _canonical_slot_for("M1", s2sym)
            row: Dict[str, Any] = {
                "day_idx": day_idx,
                "date": date_str,
                "spot_true": pstate.spot_true,
                "spot_index": pstate.spot_index,
                "fed_rate": pstate.fed_rate,
                "credit_spread": pstate.credit_spread,
                "copper_idx": pstate.copper_idx,
                "power_price": pstate.power_price,
                "grid_cap_gpu": pstate.grid_cap_gpu,
                "k_active": pstate.k_active,
                "k_pipeline": pstate.k_pipeline,
                "effective_supply": pstate.effective_supply,
                "total_demand": pstate.total_demand,
                "utilization": pstate.utilization,
                "tech_efficiency": pstate.tech_efficiency,
                "jevons_mult": pstate.jevons_mult,
                "gen_sub": pstate.gen_sub,
                "api_price_idx": pstate.api_price_idx,
                "crunch_spread": pstate.crunch_spread,
                "retail_sentiment": self.info_bus.retail_sentiment,
                "realized_vol_20d": rvol,
                "trades": day_trades,
                "spread_volume": day_spread_vol,
                "checked_spread_orders": self.exchange.checked_spread_orders - checked_before,
                "filled_spread_orders": self.exchange.filled_spread_orders - filled_before,
                "implied_spread_volume": self.exchange.implied_spread_volume - implied_before,
                "native_spread_volume": day_spread_vol - (self.exchange.implied_spread_volume - implied_before),
                "expiry_settlement": float("nan"),
                "expiry_gap_m1": float("nan"),
                "liq_count": day_liqs,
                "liq_contracts": day_liq_qty,
                "is_roll_window": int(self.calendar.is_roll_window(day_idx, 5)),
                "m1_dte": self.calendar.dte(s2sym[m1_actual_slot], day_idx),
                "participation_factor": round(
                    participation_ramp_factor(
                        day_idx,
                        self.config.participation_floor,
                        self.config.participation_ramp_days,
                    ),
                    6,
                ),
            }
            for stage, observed in (("after_mm", after_mm), ("before_arb", before_arb)):
                for side in ("bid", "ask"):
                    px = getattr(observed, "best_" + side, None)
                    row[f"M1_{side}_{stage}"] = px / SCALE if px is not None else float("nan")
            row["M1_bid"] = row["M1_ask"] = float("nan")

            # Canonical 5-slot proxy columns
            for bare in TENOR_SLOTS:
                actual_slot = _canonical_slot_for(bare, s2sym)
                sym = s2sym[actual_slot]
                if self.config.enable_futures and sym in self.exchange.books:
                    b = self.exchange.books[sym]
                    m_usd = b.mark_price / SCALE
                    bb = b.best_bid()
                    ba = b.best_ask()
                    if bare == "M1":
                        row["M1_bid"] = bb / SCALE if bb is not None else float("nan")
                        row["M1_ask"] = ba / SCALE if ba is not None else float("nan")
                    sp = (ba - bb) / SCALE if (bb is not None and ba is not None) else float("nan")
                    row[f"{bare}_sym"] = sym
                    row[f"{bare}_price"] = m_usd
                    row[f"{bare}_spread"] = sp
                    row[f"{bare}_vol"] = b.daily_volume
                    row[f"{bare}_oi"] = b.open_interest
                else:
                    row[f"{bare}_sym"] = sym
                    row[f"{bare}_price"] = pstate.spot_index
                    row[f"{bare}_spread"] = 0.0
                    row[f"{bare}_vol"] = 0
                    row[f"{bare}_oi"] = 0

            # Full-curve volume, OI, spread & fragmentation diagnostics across ALL active books!
            tot_vol = 0
            tot_oi = 0
            all_spreads: List[float] = []
            far_spreads: List[float] = []
            zero_vol_cnt = 0
            far_zero_vol_cnt = 0
            far_cnt = 0
            g1_vol = g1_oi = g2_vol = g2_oi = 0
            for slot in self.calendar.slot_names:
                sym = s2sym[slot]
                if self.config.enable_futures and sym in self.exchange.books:
                    b = self.exchange.books[sym]
                    tot_vol += b.daily_volume
                    tot_oi += b.open_interest
                    if b.daily_volume == 0:
                        zero_vol_cnt += 1
                    bb, ba = b.best_bid(), b.best_ask()
                    if bb is not None and ba is not None:
                        all_spreads.append((ba - bb) / SCALE)
                    dte_s = self.calendar.dte(sym, day_idx)
                    if dte_s >= 240:
                        far_cnt += 1
                        if b.daily_volume == 0:
                            far_zero_vol_cnt += 1
                        if bb is not None and ba is not None:
                            far_spreads.append((ba - bb) / SCALE)
                    if slot.startswith("G1_"):
                        g1_vol += b.daily_volume
                        g1_oi += b.open_interest
                    elif slot.startswith("G2_"):
                        g2_vol += b.daily_volume
                        g2_oi += b.open_interest

            row["total_volume"] = tot_vol
            row["total_oi"] = tot_oi
            row["all_slots_vol_sum"] = tot_vol
            row["curve_avg_spread"] = float(np.mean(all_spreads)) if all_spreads else float("nan")
            row["curve_zero_vol_frac"] = zero_vol_cnt / max(1, expected_books)
            row["far_12m_24m_avg_spread"] = float(np.mean(far_spreads)) if far_spreads else float("nan")
            row["far_12m_24m_zero_vol_frac"] = (far_zero_vol_cnt / far_cnt) if far_cnt > 0 else float("nan")
            row["gen1_spot_true"] = pstate.gen1_spot_true
            row["gen2_spot_norm_true"] = pstate.gen2_spot_norm_true
            row["gen2_share"] = pstate.gen2_share
            row["gen2_perf_ratio"] = pstate.gen2_perf_ratio
            row["index_manip_bps"] = pstate.index_manip_bps
            row["outlier_trimmed"] = int(pstate.outlier_trimmed)
            row["surveillance_flag"] = int(pstate.surveillance_flag)
            row["giant_withhold_frac"] = pstate.giant_withhold_frac
            row["giant_quote_skew"] = pstate.giant_quote_skew
            row["pos_limit_rejections"] = self.exchange.pos_limit_rejections - pos_lim_rej_before
            if self.calendar.split_gpu_models:
                g2_m1_sym = s2sym.get("G2_M1")
                g2_b = self.exchange.books.get(g2_m1_sym) if g2_m1_sym else None
                row["G1_total_vol"] = g1_vol
                row["G1_total_oi"] = g1_oi
                row["G2_total_vol"] = g2_vol
                row["G2_total_oi"] = g2_oi
                row["G2_M1_price"] = (g2_b.mark_price / SCALE) if g2_b else pstate.gen2_spot_norm_index
                g2_bb = g2_b.best_bid() if g2_b else None
                g2_ba = g2_b.best_ask() if g2_b else None
                row["G2_M1_spread"] = ((g2_ba - g2_bb) / SCALE) if (g2_bb is not None and g2_ba is not None) else float("nan")

            row["basis_m1"] = row["M1_price"] - (pstate.gen1_spot_index if self.calendar.split_gpu_models else pstate.spot_index)
            row["slope_q2_m1"] = row["Q2_price"] - row["M1_price"]
            row["slope_q3_m1"] = row["Q3_price"] - row["M1_price"]
            row["slope_m2_m1"] = row["M2_price"] - row["M1_price"]
            row["butterfly_q1"] = row["Q1_price"] - 0.5 * (row["M2_price"] + row["Q2_price"])
            row["nc_lev_equity"] = self.exchange.equity("NC_LEV_HIGH") / SCALE
            nc_lev = self.agent_map["NC_LEV_HIGH"]
            row["nc_lev_cash"] = nc_lev.physical.operating_cash if nc_lev.physical else 0.0
            row["nc_lev_credit_avail"] = nc_lev.physical.credit_available if nc_lev.physical else 0.0
            row["nc_lev_repo_drawn"] = nc_lev.physical.warehouse_repo_drawn if nc_lev.physical else 0.0
            row["nc_lev_pos"] = sum(p.qty for p in self.exchange.accounts["NC_LEV_HIGH"].positions.values())

            row["active_agents"] = sum(1 for a in self.agents if a.active)
            row["active_retail"] = sum(1 for a in self.agents if a.role is AgentRole.RETAIL and a.active)
            row["mm_halted_cnt"] = sum(
                1
                for m in self.mm_agents
                if isinstance(m, MarketMakerAgent)
                and (day_idx < m.halt_until_day or bool((m.current_override or {}).get("halted_slots")))
            )
            row["risk_override_active"] = sum(
                1
                for ro in self.risk_officers
                if isinstance(ro, CrisisRiskOfficerAgent)
                and day_idx <= ro.override_expiry_day
                and (
                    abs(float((ro.directive.risk_override or {}).get("spread_mult", 1.0)) - 1.0) > 0.05
                    or abs(float((ro.directive.risk_override or {}).get("size_mult", 1.0)) - 1.0) > 0.05
                    or bool((ro.directive.risk_override or {}).get("halted_slots"))
                )
            )
            row["kol_sentiment"] = self.info_bus.kol_sentiment
            row["predator_pos"] = (
                sum(p.qty for p in self.exchange.accounts["PREDATOR_APEX"].positions.values())
                if "PREDATOR_APEX" in self.exchange.accounts else 0
            )
            row["capex_mult_ema"] = self.world._capex_mult_ema
            row["demand_mult_ema"] = self.world._demand_mult_ema

            cur_m1_sym = s2sym[m1_actual_slot]
            cur_m1_usd = row["M1_price"]
            if prev_m1_usd is not None and prev_m1_sym == cur_m1_sym and prev_m1_usd > 0:
                m1_ret_hist.append(cur_m1_usd / prev_m1_usd - 1.0)
            elif self.config.v4_mode:
                m1_ret_hist.append(None)
            prev_m1_usd = cur_m1_usd
            prev_m1_sym = cur_m1_sym

            # Record compact public trajectory entry for rich v4.3 LLM context
            self._trajectory_hist.append({
                "s": day_idx,
                "spot": round(pstate.spot_index, 2),
                "M1": round(row["M1_price"], 2),
                "Q1": round(row["Q1_price"], 2),
                "Q2": round(row["Q2_price"], 2),
                "Q3": round(row["Q3_price"], 2),
                "slp2": round(row["slope_q2_m1"], 2),
                "bfly": round(row["butterfly_q1"], 2),
                "rvol": round(rvol * 100.0, 1),
                "oi": int(tot_oi),
                "vol": int(tot_vol),
                "sent": round(self.info_bus.retail_sentiment, 2),
            })

            # 7. Off-exchange physical cashflows, EOD margin transfers, and v4 covenants / LP redemptions
            covenant_alerts: Set[str] = set()
            for a in self.agents:
                fine_usd = 0.0
                if self.config.enable_giant_manipulation and a.agent_id == "NC_GIANT_LOW" and pstate.surveillance_flag:
                    # CORTEX index surveillance sanction on detected >5% deliberate quote spoofing
                    fine_usd = 120_000.0
                phys_pnl = a.on_eod_physical(
                    day_idx, pstate.spot_true, pstate.power_price, pstate.fed_rate,
                    pstate.credit_spread, pstate.api_price_idx, pstate.utilization,
                    gen1_spot_true=pstate.gen1_spot_true,
                    gen2_spot_norm_true=pstate.gen2_spot_norm_true,
                    giant_withhold_frac=giant_withhold if a.agent_id == "NC_GIANT_LOW" else 0.0,
                    surveillance_fine_usd=fine_usd,
                )
                if self.config.enable_futures:
                    a.handle_margin_transfer(self.exchange)
                    cov_ev = a.evaluate_covenant_or_redemption(day_idx, self.exchange)
                    if cov_ev is not None:
                        covenant_alerts.add(a.agent_id)
                        self._lifecycle_events.append({
                            "day_idx": day_idx,
                            "date": date_str,
                            "event": cov_ev,
                            "agent_id": a.agent_id,
                            "role": a.role.value,
                        })
                        if cov_ev == "INSOLVENCY":
                            self.exchange.cancel_all_for_agent(a.agent_id)
                            acc_ins = self.exchange.accounts[a.agent_id]
                            if self.config.v43_realism:
                                for sym in sorted(
                                    list(acc_ins.positions.keys()),
                                    key=lambda s: (self.calendar.dte(s, day_idx), -abs(acc_ins.qty(s))),
                                ):
                                    q_ins = acc_ins.qty(sym)
                                    if q_ins == 0:
                                        continue
                                    side_ins = Side.SELL if q_ins > 0 else Side.BUY
                                    self.exchange.submit_order(
                                        a.agent_id, sym, side_ins, abs(q_ins),
                                        OrderType.MARKET, reduce_only=True, is_liquidation=True,
                                    )
                                    if acc_ins.qty(sym) != 0:
                                        self.exchange._adl_takeover_position(a.agent_id, sym)
                            else:
                                for sym in list(acc_ins.positions.keys()):
                                    self.exchange._adl_takeover_position(a.agent_id, sym)
                            if self.config.v43_realism and acc_ins.total_abs_qty() == 0 and acc_ins.wallet_balance < 0:
                                ins_liqs = self.exchange.finalize_post_settlement_deficits()
                                for le in ins_liqs:
                                    day_liqs += 1
                                    row["liq_count"] += 1
                eq_now = self.exchange.equity(a.agent_id) / SCALE
                a.observe_daily_equity(eq_now)
                dep_now = self.exchange.accounts[a.agent_id].net_deposits / SCALE
                fut_pnl = (eq_now - prev_fut_eq[a.agent_id]) - (dep_now - prev_net_dep[a.agent_id])
                prev_fut_eq[a.agent_id] = eq_now
                prev_net_dep[a.agent_id] = dep_now
                a.observe_daily_futures_pnl(fut_pnl)
                a.daily_futures_pnl.append(fut_pnl)
                a.daily_total_pnl.append(phys_pnl + fut_pnl)

            # 8. Post-transfer EOD liquidation check & expiring contract settlement
            if self.config.enable_futures:
                eod_liqs = self.exchange.check_liquidations(protected_agents=protected_liq_ids)
                for le in eod_liqs:
                    day_liqs += 1
                    day_liq_qty += le.contracts_closed
                    row["liq_count"] += 1
                    row["liq_contracts"] += le.contracts_closed
                    ag = self.agent_map.get(le.agent_id)
                    if ag is not None:
                        ag._since_wakeup_liqs += 1
                    self._recent_liq_tape.append({
                        "sess": day_idx,
                        "role": self.role_by_agent[le.agent_id].value,
                        "qty": le.contracts_closed,
                    })

                row["trades"] = self.exchange._next_trade_id - trades_before
                for bare in TENOR_SLOTS:
                    sym = s2sym[_canonical_slot_for(bare, s2sym)]
                    b = self.exchange.books[sym]
                    row[f"{bare}_vol"] = b.daily_volume
                    row[f"{bare}_oi"] = b.open_interest
                tot_vol_eod = sum(self.exchange.books[s2sym[sl]].daily_volume for sl in self.calendar.slot_names)
                tot_oi_eod = sum(self.exchange.books[s2sym[sl]].open_interest for sl in self.calendar.slot_names)
                row["total_volume"] = tot_vol_eod
                row["all_slots_vol_sum"] = tot_vol_eod
                row["total_oi"] = tot_oi_eod
                expiring_syms = self.calendar.expiring_on_day.get(day_idx, ())
                if expiring_syms:
                    for sym in expiring_syms:
                        acls = self.calendar.contracts[sym].asset_class
                        fsp_usd = self.world.trailing_index_avg(
                            self.config.exchange_config.settlement_avg_days, asset_class=acls,
                        )
                        settle_liqs = self.exchange.settle_expiring_contract(
                            sym,
                            usd_to_micro(fsp_usd),
                            cover_deficits=(not self.config.v4_mode),
                        )
                        if sym == cur_m1_sym:
                            final_price = self.exchange.last_settlements[sym]
                            row["expiry_settlement"] = final_price / SCALE
                            row["expiry_gap_m1"] = (usd_to_micro(cur_m1_usd) - final_price) / SCALE
                        for le in settle_liqs:
                            day_liqs += 1
                            row["liq_count"] += 1
                            ag = self.agent_map.get(le.agent_id)
                            if ag is not None:
                                ag._since_wakeup_liqs += 1
                    if self.config.v4_mode:
                        for h in self.hedger_agents:
                            h.handle_margin_transfer(self.exchange)
                        post_liqs = self.exchange.finalize_post_settlement_deficits()
                        for le in post_liqs:
                            day_liqs += 1
                            row["liq_count"] += 1
                            ag = self.agent_map.get(le.agent_id)
                            if ag is not None:
                                ag._since_wakeup_liqs += 1
                for a in self.agents:
                    eq_after = self.exchange.equity(a.agent_id) / SCALE
                    dep_after = self.exchange.accounts[a.agent_id].net_deposits / SCALE
                    adj = (eq_after - prev_fut_eq[a.agent_id]) - (dep_after - prev_net_dep[a.agent_id])
                    if abs(adj) > 1e-9:
                        a.observe_daily_futures_pnl(adj)
                        a.daily_futures_pnl[-1] += adj
                        a.daily_total_pnl[-1] += adj
                    prev_fut_eq[a.agent_id] = eq_after
                    prev_net_dep[a.agent_id] = dep_after

                err = self.exchange.conservation_error()
                max_abs_err = max(max_abs_err, abs(err))
                if self.config.check_conservation_every_day and err != 0:
                    self.exchange.assert_conservation(f"day={day_idx} date={date_str}")
                row["conservation_err_micro"] = err
                row["insurance_fund"] = self.exchange.insurance_fund / SCALE
                row["fee_pool"] = self.exchange.fee_pool / SCALE
            else:
                row["conservation_err_micro"] = 0
                row["insurance_fund"] = self.config.exchange_config.init_insurance_fund_usd
                row["fee_pool"] = 0.0

            last_total_oi = row["total_oi"]
            vol_10d_hist.append(row["total_volume"])
            total_trades += row["trades"]
            liq_5d_hist.append((day_liqs, day_liq_qty))

            # 8b. Record lagged COT report (respects cot_disclosure_mode: realtime / delayed_3d / delayed_10d / opaque!)
            if self.config.enable_futures and self.config.enable_cot_predator and (day_idx % max(1, self.config.cot_period_days) == 0):
                if len(self.exchange.books) == expected_books:
                    cot = self.exchange.compute_cot_report(
                        as_of_day=day_idx,
                        publish_day=day_idx + self.config.cot_lag_days,
                        role_by_agent=self.role_by_agent,
                        recent_liq_count_5d=sum(x[0] for x in liq_5d_hist),
                        recent_liq_contracts_5d=sum(x[1] for x in liq_5d_hist),
                        hide_concentration=(self.config.cot_disclosure_mode == "opaque"),
                    )
                    if cot.publish_day == day_idx:
                        self._latest_cot = cot
                        self._cot_published_history.append(cot.to_compact_dict())
                    else:
                        self._cot_queue.append(cot)

            daily_rows.append(row)

            # 9. Slow-layer strategic LLM wakeup evaluation
            if self.config.enable_futures and day_idx < total_days - 1 and len(self.exchange.books) == expected_books:
                eod_snap = _make_snap(self.config.slices_per_day, sum(x[0] for x in liq_5d_hist), sum(x[1] for x in liq_5d_hist))
                self._evaluate_wakeups(
                    day_idx, eod_snap, covenant_alerts, day_liqs, day_liq_qty,
                    float(row["butterfly_q1"]), basis_m1=float(row["basis_m1"]), premarket_woke=premarket_woke,
                )

            # Optional progress telemetry callback
            if self.config.progress_callback is not None and (day_idx % 21 == 0 or day_idx == total_days - 1):
                try:
                    self.config.progress_callback({
                        "day_idx": day_idx,
                        "total_days": total_days,
                        "date": date_str,
                        "elapsed_sec": round(time.perf_counter() - t0, 1),
                        "total_wakeups": sum(a.wakeup_count for a in self.strategic_agents),
                        "active_agents": row["active_agents"],
                        "m1_price": row["M1_price"],
                        "spot_index": row["spot_index"],
                        "conservation_err": max_abs_err,
                    })
                except Exception:
                    pass

        # Build summaries
        daily_df = pd.DataFrame(daily_rows)
        summary_rows: List[Dict[str, Any]] = []
        for a in self.agents:
            acc = self.exchange.accounts[a.agent_id]
            fut_eq = self.exchange.equity(a.agent_id) / SCALE
            net_dep = acc.net_deposits / SCALE
            fut_pnl_tot = (fut_eq - a.init_futures_cash) - net_dep
            phys_pnl_tot = sum(a.physical.daily_physical_pnl) if a.physical else 0.0
            tot_pnl = fut_pnl_tot + phys_pnl_tot
            dp = np.asarray(a.daily_total_pnl, dtype=float)
            fp = np.asarray(a.daily_futures_pnl, dtype=float)
            cap_base = max(1.0, a.effective_init_capital)
            cum_f = np.cumsum(fp) + cap_base
            base_cap = cap_base + max(0.0, net_dep - (a.onboarding_cash_usd if a.init_futures_cash == 0.0 else 0.0)) + (a.physical.credit_limit if a.physical else 0.0)
            peak_f = np.maximum.accumulate(np.maximum(cum_f, cap_base))
            mdd_f = float(np.min((cum_f - peak_f) / max(1.0, base_cap))) if a.effective_init_capital > 0 else 0.0
            dp_sharpe = (
                dp[a.onboard_day:]
                if (self.config.v43_realism and a.onboard_day > 0 and len(dp) > a.onboard_day + 5)
                else dp
            )
            sharpe_tot = float((dp_sharpe.mean() / dp_sharpe.std()) * np.sqrt(252.0)) if dp_sharpe.std() > 1e-6 else 0.0
            exch_bankrupt = bool(acc.is_bankrupt or (self.config.v43_realism and acc.ever_bankrupt))
            corp_insolv = bool(a.physical.is_insolvent) if a.physical else False
            is_bankrupt_any = bool(exch_bankrupt or corp_insolv) if self.config.v43_realism else bool(acc.is_bankrupt)
            summary_rows.append({
                "agent_id": a.agent_id,
                "name": a.name,
                "role": a.role.value,
                "init_futures_cash": a.effective_init_capital,
                "final_futures_equity": fut_eq,
                "futures_pnl": fut_pnl_tot,
                "physical_pnl": phys_pnl_tot,
                "total_pnl": tot_pnl,
                "daily_total_pnl_std": float(dp.std()),
                "daily_phys_pnl_std": float(np.std(a.physical.daily_physical_pnl)) if a.physical else 0.0,
                "sharpe_total": sharpe_tot,
                "max_dd_futures": mdd_f,
                "fees_paid": acc.fees_paid / SCALE,
                "liquidations": acc.liquidation_count,
                "adl_haircut": acc.adl_haircut_paid / SCALE,
                "bankrupt": is_bankrupt_any,
                "exchange_bankrupt": exch_bankrupt,
                "corp_insolvent": corp_insolv,
                "margin_call_days": a.physical.margin_call_days if a.physical else 0,
                "distressed_mc_days": a.physical.distressed_margin_call_days if a.physical else 0,
                "repo_mc_days": a.physical.repo_funded_mc_days if a.physical else 0,
                "credit_exhausted_days": a.physical.credit_exhausted_days if a.physical else 0,
                "distressed": a.physical.distressed if a.physical else False,
                "final_op_cash": a.physical.operating_cash if a.physical else 0.0,
                "final_credit_drawn": a.physical.credit_drawn if a.physical else 0.0,
                "final_wh_repo_drawn": a.physical.warehouse_repo_drawn if a.physical else 0.0,
                "cum_interest_paid": a.physical.cum_interest_paid if a.physical else 0.0,
                "cum_surveillance_fines": a.physical.cum_surveillance_fines if a.physical else 0.0,
                "pos_limit_rejections": self.exchange.pos_limit_rejections_by_agent.get(a.agent_id, 0),
                "wakeups": a.wakeup_count,
                # v4 extra audit fields
                "onboard_day": a.onboard_day,
                "covenant_breaches": a.physical.covenant_breaches if a.physical else 0,
                "restructurings": a.physical.restructuring_count if a.physical else 0,
                "emergency_wires": a.physical.emergency_transfers if a.physical else 0,
                "lp_redemptions": a._lp_redemption_count,
                "public_credibility": round(a.public_credibility, 3),
                "episodic_lessons": len(a.episodic_lessons),
            })
        agent_summary_df = pd.DataFrame(summary_rows)
        liq_rows = [
            {
                "day_idx": le.day_idx,
                "date": self.calendar.date_str(le.day_idx),
                "slice_idx": le.slice_idx,
                "agent_id": le.agent_id,
                "role": self.agent_map[le.agent_id].role.value,
                "equity_before": le.equity_before / SCALE,
                "mm_before": le.mm_before / SCALE,
                "contracts_closed": le.contracts_closed,
                "deficit": le.deficit_micro / SCALE,
                "covered_by_if": le.covered_by_if / SCALE,
                "covered_by_adl": le.covered_by_adl / SCALE,
                "adl_takeover_qty": le.adl_takeover_qty,
            }
            for le in self.exchange.liquidations
        ]
        liquidations_df = pd.DataFrame(liq_rows, columns=[
            "day_idx", "date", "slice_idx", "agent_id", "role", "equity_before",
            "mm_before", "contracts_closed", "deficit", "covered_by_if",
            "covered_by_adl", "adl_takeover_qty",
        ])

        return SimulationResult(
            label=self.config.label,
            config=self.config,
            daily_df=daily_df,
            agent_summary_df=agent_summary_df,
            liquidations_df=liquidations_df,
            agent_daily_total_pnl={a.agent_id: a.daily_total_pnl for a in self.agents},
            agent_daily_phys_pnl={a.agent_id: (a.physical.daily_physical_pnl if a.physical else []) for a in self.agents},
            decisions=self.recorder.records if self.recorder is not None else [],
            info_delays=self.info_bus.avg_delay_by_role(),
            events=self.events,
            max_abs_conservation_err=max_abs_err,
            total_trades=total_trades,
            elapsed_sec=time.perf_counter() - t0,
            lifecycle_events=self._lifecycle_events,
            cheap_talk_events=self._cheap_talk_events,
        )
