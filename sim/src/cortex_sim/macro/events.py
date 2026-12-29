"""Historically grounded 2023-2026 multi-domain macro, commodity, and AI event catalog."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List

from ..calendar import TradingCalendar
from ..types import EventCategory


_ANON_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    # Specific multi-word phrases first (case-insensitive word/phrase scrubbing)
    (r"\bCobre Panama\b", "a major overseas copper mine"),
    (r"\bThree Mile Island Unit 1\b", "a decommissioned nuclear plant"),
    (r"\bEscondida\s*&\s*DRC\s*Kamoa-Kakula\b", "two major overseas"),
    (r"\bOyu Tolgoi\b", "a major underground mine"),
    (r"\bNorthern Virginia\b", "Region-A"),
    (r"\bEastern US\b", "Region-A"),
    (r"\bNorth America and Europe\b", "major regions"),
    (r"\bMidwest\s*&\s*Texas\b", "Regions A and B"),
    (r"\bUS\s*&\s*EU\b", "major regions"),
    (r"\bPJM\s*&\s*ERCOT\b", "Major Grid Operators A and B"),
    (r"\bCOMEX/LME\b", "global benchmark"),
    (r"\bSilicon Data\b", "an index provider"),
    (r"\bFortune 500\b", "large enterprise"),
    (r"\bDeepSeek-R1\b", "Efficiency Lab D reasoning model"),
    (r"\bDeepSeek-V3\b", "Efficiency Lab D MoE model"),
    (r"\bDeepSeek\b", "Efficiency Lab D"),
    (r"\bOpenAI DevDay\b", "Frontier Lab A developer event"),
    (r"\bOpenAI\b", "Frontier Lab A"),
    (r"\bClaude 3 Opus\b", "Frontier Lab B flagship model"),
    (r"\bClaude 3\b", "Frontier Lab B model"),
    (r"\bGemini Flash\b", "Hyperscaler Lab C fast model"),
    (r"\bLlama 3\.1 405B\b", "Open Lab B 405B open-weight model"),
    (r"\bLlama 2\b", "Open Lab B open-weight model"),
    (r"\bMixtral 8x7B\b", "Open Lab C sparse MoE model"),
    (r"\bGPT-4 Turbo\b", "Frontier Lab A turbo model"),
    (r"\bGPT-4o\b", "Frontier Lab A multimodal model"),
    (r"\bGPT-4\b", "Frontier Lab A flagship model"),
    (r"\bSora\b", "Frontier Lab A video model"),
    (r"\bo1 preview\b", "a test-time reasoning preview"),
    (r"\bStargate\b", "Mega-Infra"),
    (r"\bTSMC\b", "Lead Foundry"),
    (r"\bNVIDIA\b", "Lead GPU Vendor"),
    (r"\bMeta\b", "Open Lab B"),
    (r"\bSVB\b", "a major regional bank"),
    (r"\bFOMC\b", "the central bank committee"),
    (r"\bFed\b", "Central Bank"),
    (r"\bERCOT\b", "Grid Operator B"),
    (r"\bPJM\b", "Grid Operator A"),
    (r"\bCoWoS-[SL]\b", "advanced packaging"),
    (r"\bCoWoS\b", "advanced packaging"),
    (r"\bBlackwell\s+B200/B300\b", "Next-Gen GPU"),
    (r"\bBlackwell\s+B200\b", "Next-Gen GPU"),
    (r"\bBlackwell\b", "Next-Gen"),
    (r"\bGB200\s+NVL72\b", "Next-Gen high-density"),
    (r"\bGB200\b", "Next-Gen"),
    (r"\bB200/B300\b", "Next-Gen GPU"),
    (r"\bB200\b", "Next-Gen GPU"),
    (r"\bB300\b", "Next-Gen-2 GPU"),
    (r"\bRubin\b", "Gen-Next+1"),
    (r"\bHopper/H200\b", "Gen-1/Gen-1.5 GPU"),
    (r"\bHopper\s+HGX\b", "Gen-1 GPU server"),
    (r"\bHopper-collateralized\b", "Gen-1 GPU-collateralized"),
    (r"\bHopper\b", "Gen-1 GPU"),
    (r"\bH100/H200\b", "Gen-1/Gen-1.5 GPU"),
    (r"\bH100-equivalent\b", "standardized GPU-equivalent"),
    (r"\bH100s\b", "Gen-1 GPUs"),
    (r"\bH100\b", "Gen-1 GPU"),
    (r"\bH200\b", "Gen-1.5 GPU"),
    (r"\bA800/H800\b", "export-variant GPUs"),
    (r"\bH20\b", "export-variant"),
    (r"\bHGX\b", "multi-GPU"),
    (r"\bvLLM\b", "serving-engine"),
    (r"\bPeruvian\b", "Region-S"),
    (r"\bPanama\b", "Region-P"),
    (r"\bChilean\b", "Region-C"),
    (r"\bChinese\b", "overseas"),
    (r"\bChina\b", "Region-E"),
    (r"\bTaiwan\b", "Foundry-Region"),
    (r"\bTexas\b", "Region-B"),
    (r"\bWestern\b", "Domestic"),
    (r"\bUS\b", "Domestic"),
    (r"\bCX\d{4}\b", "front-month contract"),
    # Remove explicit calendar years and month names so timeline cannot be reverse-mapped
    (r"\b202[2-8]\s*[-–]\s*202[2-8]\b", "multi-year"),
    (r"\b202[2-8]\s+H[12]\b", "upcoming half-year"),
    (r"\b202[2-8]\s+Q[1-4]\b", "upcoming quarter"),
    (r"\b202[2-8]\b", "forward"),
    (r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b", "recent"),
)

_COMPILED_ANON = [(re.compile(pat, flags=re.IGNORECASE), rep) for pat, rep in _ANON_REPLACEMENTS]


def anonymize_event_text(text: str) -> str:
    """Scrub real dates, years, companies, products, and regions while preserving full causal narrative semantics."""
    out = str(text or "")
    for rx, rep in _COMPILED_ANON:
        out = rx.sub(rep, out)
    # Collapse duplicate spaces cleanly
    return re.sub(r"\s{2,}", " ", out).strip()


@dataclass(frozen=True)
class WorldEvent:
    event_id: str
    occur_date: str              # ISO date when physical reality begins shifting
    public_date: str             # ISO date when public news wire publishes headline
    occur_day: int               # populated by build_event_catalog
    public_day: int              # populated by build_event_catalog
    category: EventCategory
    headline: str
    detail: str
    severity: float              # [0.1, 1.0]
    true_direction: float        # true net GPU price direction [-1.0, +1.0] (0 for rumors!)
    horizon_days: int            # typical lag for peak physical price impact
    is_rumor: bool = False
    # Structured physical deltas applied when day_idx >= occur_day
    fed_bps: float = 0.0         # permanent step in Fed Funds Rate (bps)
    copper_delta: float = 0.0    # fractional change to copper/transformer index
    power_price_delta: float = 0.0  # USD/MWh shift in industrial power price
    grid_cap_delta: float = 0.0  # fractional shift to energized grid ceiling
    gpu_delay_delta: float = 0.0 # change in GPU shipment/delivery lag (trading days)
    cowos_delta: float = 0.0     # fractional change to packaging/supply throughput
    train_demand_delta: float = 0.0   # fractional shock to training demand
    infer_demand_delta: float = 0.0   # fractional shock to inference demand
    efficiency_delta: float = 0.0     # fractional jump in algorithmic efficiency
    gen_sub_delta: float = 0.0        # fractional jump in next-gen substitution (depresses H100 eq)
    api_price_delta: float = 0.0      # fractional change in downstream API revenue per GPU-hr
    credit_spread_bps: float = 0.0    # shift in Neocloud debt financing spread (bps)
    order_flow_delta: float = 0.0     # shock to industry GPU ordering cadence
    half_life_days: int = 0           # 0 = permanent/step; >0 = exponential decay shock


# Raw event definitions: (id, occur, public, cat, sev, dir, horizon, headline, detail, kwargs)
_RAW_EVENTS: List[tuple] = [
    # ===================== 2023: Phase 1 — GenAI Boom & Extreme Shortage =====================
    ("E2301_FED", "2023-02-01", "2023-02-01", EventCategory.MACRO_RATE, 0.55, -0.15, 20,
     "Fed hikes 25 bps to 4.50%-4.75%; signals higher-for-longer rates",
     "The FOMC raises the federal funds rate by 25 bps, lifting floating-rate financing costs for leveraged data-center operators.",
     dict(fed_bps=25, credit_spread_bps=10)),
    ("E2302_COWOS", "2023-02-15", "2023-02-22", EventCategory.GPU_SUPPLY, 0.78, 0.72, 45,
     "TSMC CoWoS-S packaging lines hit 100% utilization; H100 lead times stretch to 36 weeks",
     "Foundry channel checks confirm advanced packaging interposer capacity is severely bottlenecked, pushing H100 server deliveries out by months.",
     dict(cowos_delta=-0.10, gpu_delay_delta=20, train_demand_delta=0.05)),
    ("E2303_SVB", "2023-03-10", "2023-03-10", EventCategory.FINANCING_CREDIT, 0.70, -0.25, 15,
     "SVB collapse triggers regional banking stress; venture & GPU-debt spreads widen",
     "Emergency liquidity fears momentarily freeze startup credit lines and widen private credit spreads on hardware-backed loans.",
     dict(credit_spread_bps=85, half_life_days=45, order_flow_delta=-0.06)),
    ("E2304_GPT4", "2023-03-12", "2023-03-14", EventCategory.AI_RELEASE, 0.96, 0.92, 30,
     "OpenAI releases GPT-4; global frontier pre-training arms race ignites",
     "Breakthrough reasoning capabilities trigger immediate GPU cluster scramble across hyperscalers, sovereign funds, and funded AI labs.",
     dict(train_demand_delta=0.28, infer_demand_delta=0.14, api_price_delta=0.12, order_flow_delta=0.20)),
    ("E2305_FED", "2023-03-22", "2023-03-22", EventCategory.MACRO_RATE, 0.50, -0.10, 15,
     "Fed hikes 25 bps despite banking turmoil, prioritizing inflation control",
     "Policy rate reaches 4.75%-5.00%, tightening debt service coverage for small GPU cloud builders.",
     dict(fed_bps=25, credit_spread_bps=10)),
    ("E2306_RUMOR", "2023-04-14", "2023-04-14", EventCategory.NOISE_RUMOR, 0.52, 0.0, 10,
     "Unconfirmed rumor: major cloud giant cancelling 25% of H100 rack orders",
     "Social media thread claims excess H100 inventory at a tier-1 hyperscaler; supply chain vendors later deny any cancellations.",
     dict(is_rumor=True)),
    ("E2307_FED", "2023-05-03", "2023-05-03", EventCategory.MACRO_RATE, 0.48, -0.10, 15,
     "Fed delivers 25 bps hike to 5.00%-5.25%",
     "Tenth consecutive rate hike pushes corporate borrowing costs to 16-year highs.",
     dict(fed_bps=25)),
    ("E2308_NVDA_GUIDE", "2023-05-20", "2023-05-24", EventCategory.GPU_SUPPLY, 0.85, 0.65, 40,
     "NVIDIA blows past Q2 guidance ($11B) on unprecedented AI data-center orders",
     "Management confirms massive backlog for Hopper HGX systems; urgent CoWoS expansion ordered for 2024.",
     dict(train_demand_delta=0.12, order_flow_delta=0.22, cowos_delta=0.06)),
    ("E2309_COPPER_PERU", "2023-06-12", "2023-06-16", EventCategory.COMMODITY_COPPER, 0.42, 0.22, 90,
     "Peruvian copper corridor protests disrupt concentrate shipments",
     "Tighter refined copper supply nudges busbar, cabling, and substation transformer lead times higher.",
     dict(copper_delta=0.07, half_life_days=90)),
    ("E2310_LLAMA2", "2023-07-16", "2023-07-18", EventCategory.AI_RELEASE, 0.68, 0.35, 30,
     "Meta releases Llama 2 open-weight models for commercial use",
     "Enterprise fine-tuning and self-hosted inference demand surges on Neocloud platforms.",
     dict(train_demand_delta=0.05, infer_demand_delta=0.10, api_price_delta=-0.04)),
    ("E2311_FED", "2023-07-26", "2023-07-26", EventCategory.MACRO_RATE, 0.52, -0.12, 20,
     "Fed hikes 25 bps to cycle peak 5.25%-5.50%",
     "Benchmark rate reaches cycle peak; leveraged Neoclouds face 10%-14% effective coupon rates on GPU-collateralized debt.",
     dict(fed_bps=25, credit_spread_bps=15)),
    ("E2312_CREDIT", "2023-08-01", "2023-08-03", EventCategory.FINANCING_CREDIT, 0.72, -0.18, 120,
     "Lead Neocloud closes $2.3B GPU-backed debt facility led by private credit",
     "Landmark financing validates H100s as collateral, accelerating large-scale 2024 Neocloud cluster orders.",
     dict(credit_spread_bps=-40, order_flow_delta=0.18)),
    ("E2313_POWER_HEAT", "2023-08-21", "2023-08-23", EventCategory.POWER_GRID, 0.55, 0.38, 25,
     "ERCOT summer heatwave drives power curtailment warnings for Texas data centers",
     "Industrial wholesale electricity spikes and tightens peak cooling reserves.",
     dict(power_price_delta=18.0, grid_cap_delta=-0.03, half_life_days=35)),
    ("E2314_COWOS_EXP", "2023-09-12", "2023-09-18", EventCategory.GPU_SUPPLY, 0.65, -0.35, 110,
     "TSMC confirms plan to more than double CoWoS capacity by late 2024",
     "Far-dated supply outlook improves, steepening expectations for 2024 H2 H100 availability.",
     dict(cowos_delta=0.14, gpu_delay_delta=-8)),
    ("E2315_EXPORT", "2023-10-15", "2023-10-17", EventCategory.REGULATION_EXPORT, 0.74, -0.22, 30,
     "US tightens AI chip export curbs, restricting A800/H800 shipments to China",
     "Diverted allocation marginally relieves near-term Western H100 waitlists while raising compliance overhead.",
     dict(train_demand_delta=-0.04, gpu_delay_delta=-4)),
    ("E2316_DEVDAY", "2023-11-05", "2023-11-06", EventCategory.API_PRICING, 0.66, 0.10, 30,
     "OpenAI DevDay launches GPT-4 Turbo and cuts API token prices up to 3x",
     "Cheaper API tokens spur developer adoption (inference up) while compressing competitor margins.",
     dict(api_price_delta=-0.16, infer_demand_delta=0.10)),
    ("E2317_COPPER_PANAMA", "2023-11-24", "2023-11-28", EventCategory.COMMODITY_COPPER, 0.76, 0.42, 120,
     "Panama orders closure of Cobre Panama (~1.5% of global copper supply)",
     "Sudden loss of a mega-mine tightens global copper market, raising electrical gear costs and data-center buildout lag.",
     dict(copper_delta=0.18, grid_cap_delta=-0.02)),
    ("E2318_MIXTRAL", "2023-12-09", "2023-12-11", EventCategory.ALGO_EFFICIENCY, 0.60, -0.25, 45,
     "Mixtral 8x7B popularizes sparse MoE architecture; vLLM & FP8 cut serving costs",
     "Early algorithmic efficiency gains ease unit compute intensity for mid-tier inference workloads.",
     dict(efficiency_delta=0.10, api_price_delta=-0.05)),

    # ===================== 2024: Phase 2 — Hopper Ramp & Backwardation =====================
    ("E2401_RUMOR", "2024-01-22", "2024-01-22", EventCategory.NOISE_RUMOR, 0.58, 0.0, 10,
     "Viral rumor: stealth lab achieves 10x training speedup with ternary weights",
     "Unverified social post sparks brief selloff in front-month compute futures before benchmark scrutiny reveals narrow scope.",
     dict(is_rumor=True)),
    ("E2402_SORA", "2024-02-14", "2024-02-15", EventCategory.AI_RELEASE, 0.76, 0.48, 45,
     "Sora text-to-video preview showcases massive multimodal compute appetite",
     "Video generation startups rush to lock multi-month GPU clusters for diffusion-transformer training.",
     dict(train_demand_delta=0.09, infer_demand_delta=0.06)),
    ("E2403_CLAUDE3", "2024-03-03", "2024-03-04", EventCategory.AI_RELEASE, 0.62, 0.25, 25,
     "Claude 3 Opus matches GPT-4; multi-lab frontier training competition intensifies",
     "Sustains strong baseline pre-training demand even as H100 supply begins ramping.",
     dict(train_demand_delta=0.05, api_price_delta=-0.04)),
    ("E2404_GTC_B200", "2024-03-16", "2024-03-18", EventCategory.GPU_SUPPLY, 0.80, -0.35, 160,
     "NVIDIA unveils Blackwell B200 architecture promising 2.5x-4x training/inference leap",
     "Announcement boosts long-run hardware substitution expectations, pushing far-month H100-equivalent futures lower.",
     dict(gen_sub_delta=0.06, order_flow_delta=0.10)),
    ("E2405_HOPPER_RAMP", "2024-04-04", "2024-04-11", EventCategory.GPU_SUPPLY, 0.82, -0.72, 40,
     "H100 HGX deliveries accelerate sharply; Neocloud waitlists fall from 36 to 12 weeks",
     "Massive wave of Q1-Q2 Hopper racks comes online across North America and Europe, pushing spot rentals downward.",
     dict(cowos_delta=0.22, gpu_delay_delta=-18, order_flow_delta=0.12)),
    ("E2406_GRID_NOVA", "2024-04-24", "2024-04-30", EventCategory.POWER_GRID, 0.58, 0.30, 120,
     "Northern Virginia substation delays push new AI campus energization into 2025-2026",
     "Utilities warn transmission upgrades lag GPU rack deliveries.",
     dict(grid_cap_delta=-0.03, power_price_delta=4.0)),
    ("E2407_API_WAR", "2024-05-12", "2024-05-14", EventCategory.API_PRICING, 0.78, -0.20, 35,
     "GPT-4o, Gemini Flash, and Chinese LLMs trigger aggressive API price war",
     "Per-token API revenue falls sharply, squeezing Crunch Spread for inference-heavy startups.",
     dict(api_price_delta=-0.22, infer_demand_delta=0.08, efficiency_delta=0.06)),
    ("E2408_CREDIT_7B", "2024-05-15", "2024-05-17", EventCategory.FINANCING_CREDIT, 0.74, -0.32, 100,
     "Neocloud raises $7.5B private debt round; leveraged GPU supply expansion surges",
     "Cheapening private credit spreads fuel aggressive multi-year cluster buildouts.",
     dict(credit_spread_bps=-35, order_flow_delta=0.22)),
    ("E2409_COPPER_SPIKE", "2024-05-17", "2024-05-20", EventCategory.COMMODITY_COPPER, 0.68, 0.30, 110,
     "COMEX/LME copper breaks record $11,100/t on AI grid demand & short squeeze",
     "Spiking copper prices inflate data-center power-distribution CapEx and extend transformer delivery windows.",
     dict(copper_delta=0.20, half_life_days=75)),
    ("E2410_NEOCLOUD_GLUT", "2024-06-18", "2024-06-25", EventCategory.GPU_SUPPLY, 0.72, -0.58, 30,
     "Open-cloud H100 spot quotes slip toward $3.00/hr as newly lit clusters compete",
     "Multiple mid-tier Neoclouds cut on-demand pricing to service high floating-rate GPU debt coupons.",
     dict(cowos_delta=0.12, gpu_delay_delta=-6)),
    ("E2411_LLAMA3", "2024-07-21", "2024-07-23", EventCategory.AI_RELEASE, 0.60, 0.20, 25,
     "Meta launches Llama 3.1 405B, boosting enterprise cluster rentals modestly",
     "405B model requires full 8x H100 nodes for serving, stabilizing HGX cluster utilization.",
     dict(infer_demand_delta=0.06, api_price_delta=-0.05)),
    ("E2412_PJM_AUCTION", "2024-07-26", "2024-07-30", EventCategory.POWER_GRID, 0.78, 0.45, 140,
     "PJM power capacity auction clears 9x higher ($269.92/MW-day) on data-center load",
     "Landmark price signal exposes looming 2025-2026 Eastern US grid capacity crunch.",
     dict(power_price_delta=12.0, grid_cap_delta=-0.04)),
    ("E2413_B200_DELAY", "2024-07-29", "2024-08-03", EventCategory.GPU_SUPPLY, 0.84, 0.62, 65,
     "Blackwell B200 CoWoS-L design flaw delays volume shipments by at least 3 months",
     "Supply-chain insiders flag top-metal mask redesign; hyperscalers extend H100/H200 rentals to bridge the gap.",
     dict(gpu_delay_delta=28, cowos_delta=-0.06, gen_sub_delta=-0.04, train_demand_delta=0.05)),
    ("E2414_RUMOR_FAB", "2024-08-27", "2024-08-27", EventCategory.NOISE_RUMOR, 0.62, 0.0, 12,
     "Unverified rumor: TSMC CoWoS-L line halted for 6 weeks after power dip",
     "Taiwan local forums spread outage rumor; TSMC confirms operations normal the next afternoon.",
     dict(is_rumor=True)),
    ("E2415_O1_REASON", "2024-09-10", "2024-09-12", EventCategory.AI_RELEASE, 0.82, 0.55, 60,
     "OpenAI unveils o1 preview: test-time compute scaling shifts demand toward inference",
     "Reasoning chains consume 5x-20x more tokens per query, creating a structural tailwind for 2025 inference.",
     dict(infer_demand_delta=0.14, train_demand_delta=0.04)),
    ("E2416_FED_CUT50", "2024-09-18", "2024-09-18", EventCategory.MACRO_RATE, 0.78, 0.18, 40,
     "Fed pivots with jumbo 50 bps rate cut to 4.75%-5.00%",
     "Easing borrowing costs lift risk appetite and gradually lower floating interest burdens on Neoclouds.",
     dict(fed_bps=-50, credit_spread_bps=-20, order_flow_delta=0.08)),
    ("E2417_NUCLEAR_TMI", "2024-09-18", "2024-09-20", EventCategory.POWER_GRID, 0.50, -0.15, 220,
     "Hyperscaler signs 20-year nuclear PPA to restart Three Mile Island Unit 1",
     "Long-term clean baseload relief, though commercial operation remains years away.",
     dict(grid_cap_delta=0.02)),
    ("E2418_FED_CUT25", "2024-11-07", "2024-11-07", EventCategory.MACRO_RATE, 0.50, 0.10, 20,
     "Fed cuts 25 bps to 4.50%-4.75%",
     "Gradual normalization continues; macro funds rotate back into AI infrastructure trades.",
     dict(fed_bps=-25)),
    ("E2419_GB200_RACK", "2024-11-12", "2024-11-17", EventCategory.GPU_SUPPLY, 0.68, 0.42, 55,
     "GB200 NVL72 liquid-cooled racks hit overheating glitches during customer validation",
     "Further near-term slippage delays transition off H100/H200 clusters into 2025.",
     dict(gpu_delay_delta=14, half_life_days=90)),
    ("E2420_H100_SUPPLY", "2024-12-03", "2024-12-09", EventCategory.GPU_SUPPLY, 0.66, -0.50, 35,
     "Record Q4 Hopper/H200 shipments push open-cloud utilization down toward 76%",
     "Seasonal year-end capacity additions soften spot rentals heading into 2025.",
     dict(cowos_delta=0.14, gpu_delay_delta=-8)),
    ("E2421_FED_HAWK", "2024-12-18", "2024-12-18", EventCategory.MACRO_RATE, 0.65, -0.18, 25,
     "Fed delivers hawkish 25 bps cut (4.25%-4.50%), halves projected 2025 cuts",
     "Sticky inflation keeps financing rates elevated longer than Neoclouds hoped.",
     dict(fed_bps=-25, credit_spread_bps=25)),
    ("E2422_DSV3", "2024-12-24", "2024-12-26", EventCategory.ALGO_EFFICIENCY, 0.72, -0.45, 35,
     "DeepSeek-V3 paper claims frontier-class 671B MoE trained on remarkably low GPU budget",
     "AI labs scrutinize FP8 mixed-precision and MLA tricks; skeptics initially downplay implications.",
     dict(efficiency_delta=0.14, train_demand_delta=-0.05)),

    # ===================== 2025: Phase 3 — Efficiency Shock & Overcapacity Fear =====================
    ("E2501_STARGATE", "2025-01-19", "2025-01-21", EventCategory.AI_RELEASE, 0.70, 0.30, 120,
     "Stargate $500B AI infrastructure consortium announced",
     "Headline bullish for long-term data-center buildout, though financing details remain staged.",
     dict(order_flow_delta=0.14, train_demand_delta=0.04)),
    ("E2502_DEEPSEEK_R1", "2025-01-20", "2025-01-27", EventCategory.ALGO_EFFICIENCY, 0.98, -0.95, 25,
     "DeepSeek-R1 shock: open-weight reasoning model rocks global AI compute valuations",
     "Markets panic over perceived structural GPU overcapacity; training budgets face urgent reassessment and API pricing plunges.",
     dict(efficiency_delta=0.38, train_demand_delta=-0.16, api_price_delta=-0.24, order_flow_delta=-0.18, half_life_days=0)),
    ("E2503_COPPER_MINE", "2025-02-10", "2025-02-14", EventCategory.COMMODITY_COPPER, 0.62, -0.25, 110,
     "Chilean Escondida & DRC Kamoa-Kakula copper mines expand output +12% YoY",
     "Higher global copper mine production cools refined copper prices and eases cable/busbar inflation.",
     dict(copper_delta=-0.15)),
    ("E2504_RUMOR_CANCEL", "2025-02-24", "2025-02-24", EventCategory.NOISE_RUMOR, 0.64, 0.0, 10,
     "Rumor: top hyperscaler abandoning 2 GW of US colocation leases",
     "Analyst channel note sparks panic selling; company clarifies it is reallocating leases across sites.",
     dict(is_rumor=True)),
    ("E2505_CREDIT_TIGHT", "2025-03-11", "2025-03-14", EventCategory.FINANCING_CREDIT, 0.72, -0.30, 50,
     "Private lenders haircut H100 collateral valuations by 25% amid falling spot rents",
     "Refinancing spreads jump for leveraged Neoclouds; several slash spot rates to stay cash-flow positive.",
     dict(credit_spread_bps=95, order_flow_delta=-0.15)),
    ("E2506_FED_HOLD", "2025-03-19", "2025-03-19", EventCategory.MACRO_RATE, 0.45, -0.08, 15,
     "Fed holds rates steady at 4.25%-4.50% citing tariff-driven inflation uncertainty",
     "No immediate rate relief for debt-heavy compute landlords.",
     dict(fed_bps=0, credit_spread_bps=10)),
    ("E2507_TARIFF_MACRO", "2025-04-02", "2025-04-03", EventCategory.REGULATION_EXPORT, 0.76, -0.28, 35,
     "Broad US tariff package sparks risk-off volatility and raises transformer import costs",
     "Dual hit: short-term macro risk-off dents speculative bids, while imported electrical gear grows pricier.",
     dict(copper_delta=0.10, credit_spread_bps=40, train_demand_delta=-0.04, half_life_days=80)),
    ("E2508_EXPORT_H20", "2025-04-14", "2025-04-15", EventCategory.REGULATION_EXPORT, 0.66, -0.18, 25,
     "US restricts H20 AI chip exports without licenses; global supply reshuffles",
     "Additional near-term softness in secondary GPU rental markets.",
     dict(infer_demand_delta=-0.03)),
    ("E2509_API_WAR2", "2025-05-06", "2025-05-08", EventCategory.API_PRICING, 0.74, -0.22, 30,
     "Second wave of inference API price cuts drives reasoning token prices down 60%",
     "Low-margin API startups face severe Crunch Spread squeeze, even as enterprise adoption accelerates.",
     dict(api_price_delta=-0.20, infer_demand_delta=0.10)),
    ("E2510_SPOT_TROUGH", "2025-06-05", "2025-06-11", EventCategory.GPU_SUPPLY, 0.65, -0.35, 25,
     "Community & Neocloud H100 spot rentals trough near $1.90-$2.20/hr",
     "Excess uncontracted Hopper capacity weighs on front-month contracts; consensus prices flat-to-down curve.",
     dict(cowos_delta=0.06, order_flow_delta=-0.10)),
    ("E2511_RUMOR_FREEZE", "2025-06-25", "2025-06-25", EventCategory.NOISE_RUMOR, 0.50, 0.0, 10,
     "Rumor: major Neocloud defaulting on interest payment — immediately retracted",
     "Brief spike in front-month short-covering panic before outlet issues correction.",
     dict(is_rumor=True)),
    ("E2512_AGENT_SURGE", "2025-07-14", "2025-07-18", EventCategory.AI_RELEASE, 0.74, 0.45, 55,
     "Autonomous coding & deep-research AI agents go mainstream; token volume doubles QoQ",
     "Jevons paradox awakens: ultra-cheap reasoning tokens trigger explosive multi-step agent compute consumption.",
     dict(infer_demand_delta=0.18, api_price_delta=0.04)),
    ("E2513_KV_EFF", "2025-08-04", "2025-08-07", EventCategory.ALGO_EFFICIENCY, 0.46, -0.15, 30,
     "Sparse attention & KV-cache quantization cut long-context memory overhead 20%",
     "Modest offset to rising agentic inference loads.",
     dict(efficiency_delta=0.06)),
    ("E2514_XFORMER", "2025-08-22", "2025-08-28", EventCategory.COMMODITY_COPPER, 0.76, 0.52, 75,
     "US large power transformer lead times hit 180 weeks; grain-oriented steel & copper bottlenecks",
     "Substations built for 2025 Q4 AI campuses face cascading commissioning delays.",
     dict(copper_delta=0.14, grid_cap_delta=-0.06, gpu_delay_delta=10)),
    ("E2515_FED_CUT25", "2025-09-17", "2025-09-17", EventCategory.MACRO_RATE, 0.55, 0.14, 25,
     "Fed resumes easing with 25 bps cut to 4.00%-4.25%",
     "Modest rate relief arrives too late to accelerate near-term power-grid construction.",
     dict(fed_bps=-25, credit_spread_bps=-15)),

    # ===================== 2025 Q4 - 2026 Q1: Phase 4 — Power Grid Crunch & Reverse Squeeze =====================
    ("E2516_GB200_SLIP", "2025-10-02", "2025-10-09", EventCategory.GPU_SUPPLY, 0.80, 0.68, 40,
     "GB200 NVL72 cable-cartridge & HBM3e yield hiccups delay Q4 cluster handoffs",
     "Enterprise buyers scrambling for year-end inference capacity are forced back into tight H100/H200 spot markets.",
     dict(gpu_delay_delta=20, cowos_delta=-0.08, gen_sub_delta=-0.03)),
    ("E2517_GRID_CRUNCH", "2025-10-24", "2025-10-30", EventCategory.POWER_GRID, 0.90, 0.85, 30,
     "PJM & ERCOT freeze 4.5 GW of pending data-center interconnections over reliability risks",
     "Hundreds of thousands of delivered GPUs sit dark in warehouses awaiting power; effective energized supply stalls.",
     dict(grid_cap_delta=-0.075, power_price_delta=16.0)),
    ("E2518_AGENT_BOOM2", "2025-11-12", "2025-11-14", EventCategory.AI_RELEASE, 0.82, 0.65, 25,
     "Wave of flagship reasoning + multimodal agents pushes inference demand past expectations",
     "Hyperscalers report 95%+ peak inference utilization and begin aggressively absorbing Neocloud spare nodes.",
     dict(infer_demand_delta=0.22, train_demand_delta=0.06, api_price_delta=0.08)),
    ("E2519_WINTER_GAS", "2025-12-03", "2025-12-05", EventCategory.POWER_GRID, 0.72, 0.55, 25,
     "Early Arctic blast spikes US natural gas and wholesale industrial power prices +35%",
     "Data-center marginal operating costs surge alongside tight energized capacity.",
     dict(power_price_delta=22.0, grid_cap_delta=-0.04, half_life_days=45)),
    ("E2520_RENT_SPIKE", "2025-12-16", "2025-12-22", EventCategory.GPU_SUPPLY, 0.86, 0.78, 15,
     "Silicon Data reports H100 spot index jumping >10% MoM; reserved rents surge sharply",
     "Short-hedged Neoclouds and consensus-bearish CTAs face severe daily variation margin calls as backwardated curve flips.",
     dict(infer_demand_delta=0.10, grid_cap_delta=-0.03)),
    ("E2601_RUMOR_SHORT", "2026-01-08", "2026-01-08", EventCategory.NOISE_RUMOR, 0.65, 0.0, 10,
     "Rumor: two major Neoclouds forced to liquidate 30,000-contract futures short books",
     "Exaggerated rumor fuels intraday squeeze frenzy in front-month CX2601.",
     dict(is_rumor=True)),
    ("E2602_SQUEEZE_PEAK", "2026-01-16", "2026-01-20", EventCategory.POWER_GRID, 0.82, 0.55, 20,
     "Reserved H100 rental rates up ~38% in 5 months; AI labs rush to lock Q2-Q3 supply",
     "Reverse squeeze breaks the 2024-2025 'perpetual deflation' narrative; far-month curve shifts sharply upward.",
     dict(infer_demand_delta=0.06, credit_spread_bps=35)),
    ("E2603_FED_CUT25", "2026-01-28", "2026-01-28", EventCategory.MACRO_RATE, 0.48, 0.08, 20,
     "Fed holds at 3.75%-4.00% after December trim; warns energy spikes complicate inflation",
     "Modestly lower rates still leave leveraged compute operators exposed to margin-call liquidity gaps.",
     dict(fed_bps=-25)),
    ("E2604_BTM_TURBINE", "2026-02-12", "2026-02-18", EventCategory.POWER_GRID, 0.64, -0.35, 90,
     "Hyperscalers deploy 3 GW of behind-the-meter gas turbines & fast-track grid bridges",
     "Signals physical power bottleneck will begin easing by late spring 2026.",
     dict(grid_cap_delta=0.09, power_price_delta=-12.0)),
    ("E2605_COPPER_AMP", "2026-03-04", "2026-03-09", EventCategory.COMMODITY_COPPER, 0.58, -0.22, 90,
     "Oyu Tolgoi underground ramp & Peruvian mine expansions add +450kt annual copper",
     "Fresh copper supply eases substation equipment pricing and trims buildout lag.",
     dict(copper_delta=-0.12)),

    # ===================== 2026 Q2 - Q4: Phase 5 — Blackwell Ramp & Crunch Spread Volatility =====================
    ("E2606_B300_RAMP", "2026-03-26", "2026-04-02", EventCategory.GPU_SUPPLY, 0.88, -0.78, 50,
     "Blackwell B200/B300 volume ramp accelerates; dark racks come online across US & EU",
     "Superior performance-per-watt triggers steep generational substitution away from H100 benchmarks.",
     dict(cowos_delta=0.22, gpu_delay_delta=-20, gen_sub_delta=0.16, grid_cap_delta=0.08)),
    ("E2607_API_WAR3", "2026-04-21", "2026-04-23", EventCategory.API_PRICING, 0.80, -0.32, 30,
     "2026 enterprise LLM API price war: flagship reasoning tokens slashed another 50%",
     "Massive Crunch Spread compression hits AI labs that locked high rents during the Q1 squeeze.",
     dict(api_price_delta=-0.24, infer_demand_delta=0.08)),
    ("E2608_RUMOR_B300", "2026-05-14", "2026-05-14", EventCategory.NOISE_RUMOR, 0.60, 0.0, 10,
     "Rumor: B300 rack shipment recall over coolant leak — debunked by OEMs",
     "Sparks a violent 2-day whipsaw before official denial.",
     dict(is_rumor=True)),
    ("E2609_DISTILL", "2026-06-08", "2026-06-11", EventCategory.ALGO_EFFICIENCY, 0.62, -0.28, 40,
     "Speculative decoding & small distilled models absorb 40% of routine enterprise queries",
     "Lowers baseline inference GPU intensity for commodity tasks.",
     dict(efficiency_delta=0.12, api_price_delta=-0.06)),
    ("E2610_FED_HOLD", "2026-06-17", "2026-06-17", EventCategory.MACRO_RATE, 0.45, -0.05, 15,
     "Fed keeps rates steady at 3.50%-3.75%; credit markets scrutinize 2027 GPU debt wall",
     "Refinancing concerns resurface for aging Hopper-collateralized debt.",
     dict(fed_bps=-25, credit_spread_bps=35)),
    ("E2611_VIDEO_GEN", "2026-07-20", "2026-07-23", EventCategory.AI_RELEASE, 0.72, 0.42, 35,
     "Real-time interactive world-model & video generation launches spark fresh compute spike",
     "Creates sharp counter-trend rally in near-month GPU rentals during summer peak.",
     dict(infer_demand_delta=0.14, train_demand_delta=0.08, power_price_delta=10.0, half_life_days=65)),
    ("E2612_SUMMER_GRID", "2026-08-10", "2026-08-12", EventCategory.POWER_GRID, 0.60, 0.32, 25,
     "Midwest & Texas heatwave briefly caps data-center expansion draw",
     "Adds whipsaw volatility to late-summer spot clearing.",
     dict(grid_cap_delta=-0.04, power_price_delta=12.0, half_life_days=40)),
    ("E2613_RUBIN_TEASE", "2026-09-14", "2026-09-18", EventCategory.GPU_SUPPLY, 0.74, -0.45, 120,
     "Next-gen Rubin architecture tape-out confirmed; 2027 performance leap accelerates depreciation",
     "Far-month Q2/Q3 H100-equivalent futures sell off on faster obsolescence expectations.",
     dict(gen_sub_delta=0.12, cowos_delta=0.08)),
    ("E2614_RUMOR_EXPORT", "2026-10-08", "2026-10-08", EventCategory.NOISE_RUMOR, 0.56, 0.0, 10,
     "Rumor: sudden global moratorium on sovereign AI GPU exports — quickly denied",
     "Short-lived volatility spike exploited by systematic spread arbitrageurs.",
     dict(is_rumor=True)),
    ("E2615_ENT_AGENTS", "2026-10-27", "2026-10-29", EventCategory.AI_RELEASE, 0.68, 0.30, 35,
     "Fortune 500 Q3 earnings highlight surging enterprise AI agent monetization",
     "Stabilizes API pricing and puts a floor under late-2026 compute demand.",
     dict(infer_demand_delta=0.10, api_price_delta=0.10)),
    ("E2616_REFI_WAVE", "2026-11-16", "2026-11-19", EventCategory.FINANCING_CREDIT, 0.64, -0.18, 45,
     "Neocloud refinancing wave: disciplined hedgers secure 6.5% terms, unhedged pay 11%+",
     "Markets reward cash-flow stability and penalize unhedged leveraged exposure.",
     dict(credit_spread_bps=15, order_flow_delta=-0.06)),
    ("E2617_YEAREND_BAL", "2026-12-08", "2026-12-10", EventCategory.GPU_SUPPLY, 0.58, 0.15, 25,
     "Year-end training runs & B300 ramp reach choppy two-way equilibrium",
     "Term structure displays active regime-switching between mild contango and backwardation.",
     dict(train_demand_delta=0.06, grid_cap_delta=0.04)),
]


SCENARIOS = ("baseline", "stress_hike_squeeze", "stress_copper_boom", "no_rumors")


def build_event_catalog(calendar: TradingCalendar, scenario: str = "baseline") -> List[WorldEvent]:
    """Compile scenario event catalog mapped to integer trading-day indices."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}. Choose one of {SCENARIOS}")
    raw = list(_RAW_EVENTS)

    if scenario == "stress_hike_squeeze":
        # Surprise +200 bps Fed hike right inside the 2025 Q4 power-grid squeeze (amplifies MG liquidity crisis)
        raw.extend([
            ("S_HIKE1", "2025-10-29", "2025-10-29", EventCategory.MACRO_RATE, 0.92, -0.15, 20,
             "[STRESS] Emergency Fed +100 bps hike on resurgent energy inflation",
             "Surprise tightening rockets floating-rate Neocloud debt coupons just as futures surge on power cuts.",
             dict(fed_bps=100, credit_spread_bps=80)),
            ("S_HIKE2", "2025-12-10", "2025-12-10", EventCategory.MACRO_RATE, 0.90, -0.15, 20,
             "[STRESS] Second emergency Fed +100 bps hike; credit lines tighten sharply",
             "Simultaneous variation margin calls and debt-service spike stress leveraged GPU operators.",
             dict(fed_bps=100, credit_spread_bps=90)),
        ])
    elif scenario == "stress_copper_boom":
        # Massive unexpected copper & transformer supply expansion in mid-2025 easing the Q4 grid bottleneck
        raw.append(
            ("S_COPPER", "2025-05-20", "2025-05-26", EventCategory.COMMODITY_COPPER, 0.88, -0.58, 120,
             "[STRESS] Mega copper discoveries & rapid transformer factory ramp slash grid lead times",
             "Global copper plunges 30% and transformer output jumps, relieving 2025 Q4 data-center energization lag.",
             dict(copper_delta=-0.30, grid_cap_delta=0.14, gpu_delay_delta=-10))
        )
    elif scenario == "no_rumors":
        raw = [r for r in raw if r[3] is not EventCategory.NOISE_RUMOR]

    events: List[WorldEvent] = []
    for eid, occ, pub, cat, sev, direc, hor, hl, det, kw in raw:
        occ_i = calendar.date_to_sim_idx(occ)
        pub_i = calendar.date_to_sim_idx(pub)
        if occ_i >= calendar.num_days:
            continue
        pub_i = min(calendar.num_days - 1, max(occ_i, pub_i))
        events.append(
            WorldEvent(
                event_id=eid,
                occur_date=occ,
                public_date=pub,
                occur_day=occ_i,
                public_day=pub_i,
                category=cat,
                headline=hl,
                detail=det,
                severity=sev,
                true_direction=direc,
                horizon_days=hor,
                **kw,
            )
        )
    events.sort(key=lambda e: (e.occur_day, e.event_id))
    return events


def event_by_occur_day(events: List[WorldEvent]) -> Dict[int, List[WorldEvent]]:
    out: Dict[int, List[WorldEvent]] = {}
    for e in events:
        out.setdefault(e.occur_day, []).append(e)
    return out
