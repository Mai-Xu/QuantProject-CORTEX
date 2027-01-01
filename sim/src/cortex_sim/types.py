"""Core fixed-point units, enums, market data structures, and LLM oracle schemas (v3 + v4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
import re
from typing import Any, Dict, List, Optional, Sequence

# Fixed-point integer scale: 1.00 USD == 1_000_000 micro-USD.
# All exchange ledger fields (cash, prices, PnL, margins, fees) use exact Python ints.
SCALE: int = 1_000_000
TICK_SIZE: int = 10_000       # $0.01 per GPU-hour
MULTIPLIER: int = 1_000       # 1,000 GPU-hours per CX-SIM contract
TENOR_SLOTS: tuple[str, ...] = ("M1", "M2", "Q1", "Q2", "Q3")
SPREAD_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("M1-M2", "M1", "M2"),
    ("M2-Q1", "M2", "Q1"),
    ("Q1-Q2", "Q1", "Q2"),
    ("Q2-Q3", "Q2", "Q3"),
)
SPREAD_PAIR_IDS: tuple[str, ...] = tuple(p[0] for p in SPREAD_PAIRS)

VALID_LISTING_MODES: tuple[str, ...] = ("classic_5", "sparse_quarterly_24m", "dense_monthly_24m")
VALID_WAREHOUSE_MODES: tuple[str, ...] = ("none", "im_only", "im_plus_vm_repo", "loose_no_haircut")
VALID_COT_MODES: tuple[str, ...] = ("delayed_3d", "realtime", "delayed_10d", "opaque")
VALID_GPU_MODEL_REGIMES: tuple[str, ...] = ("single", "conversion_factor_unified", "naive_static_merge", "split_single_model")
VALID_INDEX_GOVERNANCE: tuple[str, ...] = ("cortex", "weak")

_SLOT_TOKEN_RX = re.compile(r"^(?:G[12]_)?(?:M(?:[1-9]|1[0-9]|2[0-4])|Q[1-8])$")
_CANONICAL_TO_DENSE_MONTH: Dict[str, str] = {
    "M1": "M1",
    "M2": "M2",
    "Q1": "M4",
    "Q2": "M7",
    "Q3": "M10",
    "Q4": "M13",
    "Q5": "M16",
    "Q6": "M19",
    "Q7": "M22",
    "Q8": "M24",
}


def _slot_suite_prefix(slot: str) -> str:
    return slot[:3] if (len(slot) > 3 and slot[2] == "_" and slot[0] == "G") else ""


def is_syntactic_slot_token(token: str) -> bool:
    return bool(isinstance(token, str) and _SLOT_TOKEN_RX.match(token.strip()))


def is_valid_spread_target_key(
    key: str,
    active_slots: Optional[Sequence[str]] = None,
    active_pairs: Optional[Sequence[str]] = None,
) -> bool:
    """Validate a spread_targets key against canonical 5-bucket pairs and active curve/spread slots."""
    if not isinstance(key, str) or "-" not in key:
        return False
    if key in SPREAD_PAIR_IDS:
        return True
    if active_pairs and key in active_pairs:
        return True
    left, right = key.split("-", 1)
    if left == right or not (is_syntactic_slot_token(left) and is_syntactic_slot_token(right)):
        return False
    if _slot_suite_prefix(left) != _slot_suite_prefix(right):
        return False
    if not active_slots:
        return True
    slot_set = set(active_slots)
    if left in slot_set and right in slot_set:
        return True
    # Allow bare canonical/quarterly keys (e.g. Q3-Q4 or M2-Q1) when active_slots is split-model or dense-monthly
    if not _slot_suite_prefix(left):
        if f"G1_{left}" in slot_set and f"G1_{right}" in slot_set:
            return True
        dl = _CANONICAL_TO_DENSE_MONTH.get(left, left)
        dr = _CANONICAL_TO_DENSE_MONTH.get(right, right)
        if (dl in slot_set and dr in slot_set) or (f"G1_{dl}" in slot_set and f"G1_{dr}" in slot_set):
            return True
    return False


def resolve_slot_token_for_suite(bare_token: str, suite_slots: Sequence[str], pref: str = "") -> Optional[str]:
    """Resolve a bare slot token (e.g. 'Q1', 'Q3', 'M5') onto an actual slot within one asset suite."""
    sset = set(suite_slots)
    direct = f"{pref}{bare_token}"
    if direct in sset:
        return direct
    if bare_token in _CANONICAL_TO_DENSE_MONTH:
        mapped = f"{pref}{_CANONICAL_TO_DENSE_MONTH[bare_token]}"
        if mapped in sset:
            return mapped
    if bare_token.startswith("M") and bare_token[1:].isdigit():
        m_num = int(bare_token[1:])
        if m_num >= 3:
            q_idx = min(8, max(1, (m_num - 3) // 3 + 1))
            q_cand = f"{pref}Q{q_idx}"
            if q_cand in sset:
                return q_cand
    return None


def resolve_spread_targets_to_slots(
    spread_targets: Dict[str, float],
    active_slots: Sequence[str],
    suite_weights: Optional[Dict[str, float]] = None,
) -> List[tuple[str, str, float]]:
    """Map canonical or native spread_targets onto concrete (near_slot, far_slot, signal) triples across all active suites."""
    slots = list(active_slots or TENOR_SLOTS)
    if not slots or not spread_targets:
        return []
    by_pref: Dict[str, List[str]] = {}
    for s in slots:
        by_pref.setdefault(_slot_suite_prefix(s), []).append(s)

    resolved: List[tuple[str, str, float]] = []
    for raw_key, raw_val in spread_targets.items():
        if not isinstance(raw_key, str) or "-" not in raw_key:
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError, OverflowError):
            continue
        if not isfinite(val) or abs(val) < 1e-6:
            continue
        left, right = raw_key.strip().upper().split("-", 1)
        p_left, p_right = _slot_suite_prefix(left), _slot_suite_prefix(right)
        if p_left or p_right:
            if p_left != p_right or p_left not in by_pref:
                continue
            ns = resolve_slot_token_for_suite(left[3:], by_pref[p_left], p_left)
            fs = resolve_slot_token_for_suite(right[3:], by_pref[p_left], p_left)
            if ns and fs and ns != fs:
                resolved.append((ns, fs, val))
        else:
            for pref, grp in by_pref.items():
                if suite_weights is not None and len(by_pref) > 1:
                    w = max(0.0, float(suite_weights.get(pref, 0.0)))
                else:
                    w = 1.0 if len(by_pref) == 1 else (1.0 / len(by_pref))
                if w <= 1e-9:
                    continue
                ns = resolve_slot_token_for_suite(left, grp, pref)
                fs = resolve_slot_token_for_suite(right, grp, pref)
                if ns and fs and ns != fs:
                    resolved.append((ns, fs, val * w))
    return resolved


def resolve_halted_slots_for_active(
    raw_halted: Sequence[str],
    active_slots: Sequence[str],
    forbid_second_slot: bool = False,
) -> List[str]:
    """Resolve Risk-Officer halted_slots across 5/10/24/split-gen schedules while protecting front-month benchmark liquidity."""
    slots = list(active_slots or TENOR_SLOTS)
    if not raw_halted or not slots:
        return []
    by_pref: Dict[str, List[str]] = {}
    for s in slots:
        by_pref.setdefault(_slot_suite_prefix(s), []).append(s)

    protected = {"M1", "G1_M1", "G2_M1"}
    if forbid_second_slot:
        protected.update(("M2", "G1_M2", "G2_M2"))

    chosen_by_pref: Dict[str, str] = {}
    for raw in raw_halted:
        tok = str(raw).strip().upper()
        if not tok:
            continue
        pref = _slot_suite_prefix(tok)
        if pref:
            if pref in by_pref and pref not in chosen_by_pref:
                cand = resolve_slot_token_for_suite(tok[3:], by_pref[pref], pref)
                if cand and cand not in protected:
                    chosen_by_pref[pref] = cand
        else:
            for p_k, grp in by_pref.items():
                if p_k in chosen_by_pref:
                    continue
                cand = resolve_slot_token_for_suite(tok, grp, p_k)
                if cand and cand not in protected:
                    chosen_by_pref[p_k] = cand
        if len(chosen_by_pref) >= len(by_pref):
            break
    return list(chosen_by_pref.values())


def build_spread_pairs_for_slots(slots: tuple[str, ...] | List[str]) -> tuple[tuple[str, str, str], ...]:
    """Build adjacent calendar spread pairs within each asset suite (supports 5-slot, 8-slot, 24-slot & dual-gen)."""
    pairs: List[tuple[str, str, str]] = []
    # Group by prefix ("G1_", "G2_", or "") so split-model suites never pair across GEN1/GEN2
    by_prefix: Dict[str, List[str]] = {}
    for s in slots:
        pref = s[:3] if (len(s) > 3 and s[2] == "_" and s[0] == "G") else ""
        by_prefix.setdefault(pref, []).append(s)
    for group in by_prefix.values():
        for i in range(len(group) - 1):
            a, b = group[i], group[i + 1]
            pairs.append((f"{a}-{b}", a, b))
    return tuple(pairs)


def distribute_bucket_weights(
    bucket_weights: Dict[str, float],
    active_slots: List[str] | tuple[str, ...],
    slot_dtes: Dict[str, int],
    suite_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Map canonical 5-bucket weights {M1,M2,Q1,Q2,Q3} onto arbitrary active slot schedules (5, 8, 24, or split-gen)."""
    slots = list(active_slots)
    if not slots:
        return {}
    # Fast path for classic 5-slot
    if tuple(slots) == TENOR_SLOTS and suite_weights is None:
        raw = {s: max(0.0, float(bucket_weights.get(s, 0.0))) for s in slots}
        tot = sum(raw.values())
        return {s: v / tot for s, v in raw.items()} if tot > 1e-12 else {s: 1.0 / len(slots) for s in slots}

    # Group slots by asset prefix ("G1_", "G2_", or "")
    by_pref: Dict[str, List[str]] = {}
    for s in slots:
        pref = s[:3] if (len(s) > 3 and s[2] == "_" and s[0] == "G") else ""
        by_pref.setdefault(pref, []).append(s)

    out: Dict[str, float] = {s: 0.0 for s in slots}
    for pref, grp in by_pref.items():
        if suite_weights is not None:
            sw = max(0.0, float(suite_weights.get(pref, 0.0)))
        else:
            sw = 1.0 / len(by_pref)
        if sw <= 1e-12:
            continue
        # Map each slot in this suite to one of the 5 canonical maturity buckets by DTE / name
        buckets: Dict[str, List[str]] = {b: [] for b in TENOR_SLOTS}
        for s in grp:
            bare = s[3:] if pref else s
            dte = int(slot_dtes.get(s, 60))
            if bare == "M1":
                buckets["M1"].append(s)
            elif bare == "M2":
                buckets["M2"].append(s)
            elif bare == "Q1" or (bare.startswith("M") and 35 < dte <= 135):
                buckets["Q1"].append(s)
            elif bare == "Q2" or (bare.startswith("M") and 135 < dte <= 215):
                buckets["Q2"].append(s)
            else:
                # Q3, Q4, Q6, Q8, M11..M24 all belong to the far 9m-30m bucket!
                buckets["Q3"].append(s)
        # Distribute bucket weight with gentle front-loaded decay across slots inside the same bucket
        grp_raw: Dict[str, float] = {s: 0.0 for s in grp}
        for b in TENOR_SLOTS:
            bw = max(0.0, float(bucket_weights.get(b, 0.0)))
            members = buckets[b]
            if not members or bw <= 0.0:
                continue
            if len(members) == 1:
                grp_raw[members[0]] += bw
            else:
                # Decay weights slightly with maturity (closer tenors naturally carry slightly more flow than 24m)
                m_sorted = sorted(members, key=lambda x: slot_dtes.get(x, 999))
                dec = [0.85 ** i for i in range(len(m_sorted))]
                dsum = sum(dec)
                for s_m, w_m in zip(m_sorted, dec):
                    grp_raw[s_m] += bw * (w_m / dsum)
        gtot = sum(grp_raw.values())
        if gtot > 1e-12:
            for s, v in grp_raw.items():
                out[s] += sw * (v / gtot)
        else:
            for s in grp:
                out[s] += sw / len(grp)

    tot_all = sum(out.values())
    if tot_all > 1e-12:
        return {s: v / tot_all for s, v in out.items()}
    return {s: 1.0 / len(slots) for s in slots}


def usd_to_micro(value: float) -> int:
    return int(round(value * SCALE))


def micro_to_usd(value: int) -> float:
    return value / SCALE


def round_to_tick(price_micro: int, tick: int = TICK_SIZE) -> int:
    if price_micro >= 0:
        return ((price_micro + tick // 2) // tick) * tick
    return -(((-price_micro + tick // 2) // tick) * tick)


def participation_ramp_factor(
    day_idx: int,
    floor: float = 1.0,
    ramp_days: int = 0,
) -> float:
    """Market-adoption multiplier: linear from ``floor`` on day 0 to 1.0 on ``ramp_days``.

    ``ramp_days=0`` means no ramp (always 1.0).  ``day_idx`` is the zero-based
    simulated trading day; day 0 maps to ``floor`` and day ``ramp_days`` (252
    trading days = about one year) reaches full maturity.  The factor is strictly
    exogenous: it changes risk capacity, never anyone's strategy signals or cash.
    """
    if ramp_days <= 0:
        return 1.0
    frac = min(1.0, max(0.0, float(day_idx) / float(ramp_days)))
    return float(floor + (1.0 - floor) * frac)


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    IOC = "IOC"
    POST_ONLY = "POST_ONLY"


class OrderStatus(str, Enum):
    NEW = "NEW"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class AgentRole(str, Enum):
    NEOCLOUD = "NEOCLOUD"
    AI_LAB = "AI_LAB"
    MACRO_FUND = "MACRO_FUND"
    CTA = "CTA"
    ARBITRAGEUR = "ARBITRAGEUR"
    MARKET_MAKER = "MARKET_MAKER"
    RETAIL = "RETAIL"
    PREDATOR = "PREDATOR"
    KOL = "KOL"
    RISK_OFFICER = "RISK_OFFICER"


class EventCategory(str, Enum):
    MACRO_RATE = "MACRO_RATE"
    COMMODITY_COPPER = "COMMODITY_COPPER"
    POWER_GRID = "POWER_GRID"
    GPU_SUPPLY = "GPU_SUPPLY"
    AI_RELEASE = "AI_RELEASE"
    ALGO_EFFICIENCY = "ALGO_EFFICIENCY"
    API_PRICING = "API_PRICING"
    REGULATION_EXPORT = "REGULATION_EXPORT"
    FINANCING_CREDIT = "FINANCING_CREDIT"
    NOISE_RUMOR = "NOISE_RUMOR"
    PARTICIPANT_STATEMENT = "PARTICIPANT_STATEMENT"


class WakeupReason(str, Enum):
    MONTHLY_REVIEW = "MONTHLY_REVIEW"
    MAJOR_NEWS = "MAJOR_NEWS"
    MARGIN_WARNING = "MARGIN_WARNING"
    CRUNCH_STRESS = "CRUNCH_STRESS"
    COT_CROWDING = "COT_CROWDING"
    LIQUIDATION_SHOCK = "LIQUIDATION_SHOCK"
    COVENANT_STRESS = "COVENANT_STRESS"
    STOP_LOSS_TRIGGERED = "STOP_LOSS_TRIGGERED"
    CHEAP_TALK_ALERT = "CHEAP_TALK_ALERT"
    CRISIS_RISK_ALERT = "CRISIS_RISK_ALERT"
    KOL_BROADCAST = "KOL_BROADCAST"
    QUARTERLY_REFLECTION = "QUARTERLY_REFLECTION"
    CURVE_DISLOCATION = "CURVE_DISLOCATION"


@dataclass(frozen=True)
class ContractSpec:
    symbol: str               # e.g. CX2301
    year: int
    month: int
    list_day_idx: int
    expiry_day_idx: int
    is_quarterly: bool
    multiplier: int = MULTIPLIER
    tick_size: int = TICK_SIZE
    asset_class: str = "UNIFIED"   # UNIFIED | GEN1 | GEN2


@dataclass
class Order:
    order_id: int
    agent_id: str
    symbol: str
    side: Side
    order_type: OrderType
    price: int                # micro-USD per GPU-hr (0 for MARKET)
    qty: int                  # original integer contracts
    remaining: int            # unfilled integer contracts
    timestamp: int            # monotonic sequence number (price-time priority)
    reduce_only: bool = False
    is_liquidation: bool = False
    status: OrderStatus = OrderStatus.NEW


@dataclass(frozen=True)
class Trade:
    trade_id: int
    symbol: str
    price: int                # micro-USD per GPU-hr
    qty: int                  # integer contracts
    buyer_id: str
    seller_id: str
    aggressor_side: Side
    maker_order_id: int
    taker_order_id: int
    timestamp: int
    day_idx: int
    slice_idx: int
    is_spread_leg: bool = False
    spread_pair_id: str = ""


@dataclass
class Position:
    symbol: str
    qty: int = 0              # signed: >0 long, <0 short
    notional_basis: int = 0   # exact signed micro-USD basis (sum of dq * price * MULTIPLIER)

    def unrealized_pnl(self, mark_price: int, multiplier: int = MULTIPLIER) -> int:
        if self.qty == 0:
            return 0
        return self.qty * mark_price * multiplier - self.notional_basis

    def avg_price_usd(self, multiplier: int = MULTIPLIER) -> float:
        if self.qty == 0:
            return 0.0
        return (self.notional_basis / (self.qty * multiplier)) / SCALE


@dataclass
class OrderBookSnapshot:
    symbol: str
    slot: str
    dte: int
    best_bid: Optional[int]
    best_ask: Optional[int]
    bid_depth: int            # contracts within top 5 levels
    ask_depth: int
    last_trade: Optional[int]
    mark_price: int
    prev_settlement: int
    limit_down: int
    limit_up: int
    daily_volume: int
    open_interest: int
    signed_volume: int        # net buyer-initiated minus seller-initiated today
    ema_price: int
    bids: List[tuple[int, int]] = field(default_factory=list)
    asks: List[tuple[int, int]] = field(default_factory=list)

    @property
    def mid_price(self) -> int:
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) // 2
        return self.mark_price

    @property
    def spread_usd(self) -> float:
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_ask - self.best_bid) / SCALE
        return 0.0


@dataclass
class SpreadBookSnapshot:
    """Snapshot of a native calendar spread order book (price = near_leg - far_leg in micro-USD)."""
    pair_id: str              # e.g. "M1-M2"
    near_slot: str
    far_slot: str
    near_symbol: str
    far_symbol: str
    best_bid: Optional[int]   # best spread bid (buy near / sell far)
    best_ask: Optional[int]   # best spread ask (sell near / buy far)
    implied_bid: Optional[int]
    implied_ask: Optional[int]
    mark_spread: int          # near.mark - far.mark
    bid_depth: int
    ask_depth: int
    daily_volume: int

    @property
    def effective_bid(self) -> Optional[int]:
        vals = [v for v in (self.best_bid, self.implied_bid) if v is not None]
        return max(vals) if vals else None

    @property
    def effective_ask(self) -> Optional[int]:
        vals = [v for v in (self.best_ask, self.implied_ask) if v is not None]
        return min(vals) if vals else None

    @property
    def spread_width_usd(self) -> float:
        eb, ea = self.effective_bid, self.effective_ask
        if eb is not None and ea is not None:
            return max(0.0, (ea - eb) / SCALE)
        return 0.0


@dataclass(frozen=True)
class COTReport:
    """Lagged CFTC-style Commitments of Traders report (strictly anonymized & delayed)."""
    as_of_day: int            # day the positions were measured
    publish_day: int          # day publicly released (as_of_day + lag)
    total_oi: int
    near_oi_m1_m2: int
    producer_net: int         # Neocloud net contracts
    consumer_net: int         # AI Lab net contracts
    managed_money_net: int    # Macro + CTA + Predator net contracts
    mm_arb_net: int           # MM + Arb net contracts
    retail_net: int
    top1_short_share_near: float  # largest single short holder share of M1+M2 OI
    top2_short_share_near: float
    top1_long_share_near: float
    top2_long_share_near: float
    recent_liq_count_5d: int
    recent_liq_contracts_5d: int

    def to_compact_dict(self) -> Dict[str, Any]:
        return {
            "as_of_sess": self.as_of_day,
            "tot_oi": self.total_oi,
            "near_oi": self.near_oi_m1_m2,
            "prod_net": self.producer_net,
            "cons_net": self.consumer_net,
            "fund_net": self.managed_money_net,
            "retail_net": self.retail_net,
            "top1_short_near": round(self.top1_short_share_near, 3) if self.top1_short_share_near >= 0 else None,
            "top2_short_near": round(self.top2_short_share_near, 3) if self.top2_short_share_near >= 0 else None,
            "top1_long_near": round(self.top1_long_share_near, 3) if self.top1_long_share_near >= 0 else None,
            "top2_long_near": round(self.top2_long_share_near, 3) if self.top2_long_share_near >= 0 else None,
            "liq_5d": self.recent_liq_count_5d,
            "liq_qty_5d": self.recent_liq_contracts_5d,
        }


@dataclass
class MarketSnapshot:
    day_idx: int
    date_str: str
    slice_idx: int
    spot_index: float                      # official published lagged S_index (USD/GPU-hr)
    spot_history: List[float]              # recent official published S_index values (oldest -> newest)
    contracts: Dict[str, OrderBookSnapshot]  # keyed by symbol
    slot_to_symbol: Dict[str, str]           # active slots -> symbol
    symbol_to_slot: Dict[str, str]
    realized_vol_20d: float                # annualized realized vol of M1 returns
    fed_rate_public: float                 # last publicly announced Fed Funds Rate (e.g. 0.0525)
    retail_sentiment: float                # public aggregate retail sentiment proxy [-1, 1]
    # v4 extensions (all defaulted for backward compatibility)
    spread_books: Dict[str, SpreadBookSnapshot] = field(default_factory=dict)
    cot_report: Optional[COTReport] = None
    recent_liquidations_5d: int = 0
    recent_liq_contracts_5d: int = 0
    kol_sentiment: float = 0.0
    kol_target_slot: str = "M1"
    public_statements: List[Dict[str, Any]] = field(default_factory=list)
    # v4.3 extensions (all defaulted for full v3/v4.2 backward compatibility)
    active_slots: tuple[str, ...] = TENOR_SLOTS
    gen1_spot_index: Optional[float] = None
    gen2_spot_norm_index: Optional[float] = None
    gen2_perf_ratio: float = 2.0
    gen2_market_share: float = 0.0
    credit_spread_public: float = 0.055


@dataclass(frozen=True)
class PerceivedEvent:
    event_id: str
    day_received: int
    date_str: str
    category: EventCategory
    headline: str
    detail: str
    severity: float                        # perceived severity [0, 1]
    direction_hint: float                  # perceived net GPU price bias [-1, +1] (noisy/biased!)
    horizon_days: int                      # perceived horizon when impact materializes
    is_early_signal: bool                  # True if arrived before t_public (insider channel)
    perceived_fed_bps: float = 0.0
    perceived_copper_delta: float = 0.0
    perceived_power_delta: float = 0.0
    perceived_gpu_delay_days: float = 0.0
    perceived_demand_delta: float = 0.0
    perceived_efficiency_delta: float = 0.0
    perceived_api_delta: float = 0.0
    # v4 multi-hop & anonymized narrative metadata
    source_tier: str = "WIRE_MEDIA"        # UPSTREAM_VENDOR | INDUSTRY_INSIDER | WIRE_MEDIA | SELL_SIDE_RESEARCH | SOCIAL_KOL | WIRE_CORRECTION | PARTICIPANT_STATEMENT
    credibility: float = 0.85              # [0.1, 1.0]
    hop_count: int = 1
    stated_by: str = ""                    # anonymized speaker label for cheap talk
    headline_anon: str = ""
    detail_anon: str = ""


@dataclass
class StrategyContext:
    """Strictly causal input passed to a Slow-Layer StrategicOracle (LLM or rule-based)."""
    agent_id: str
    agent_name: str
    role: AgentRole
    persona: str
    day_idx: int
    date_str: str
    trigger_reason: WakeupReason
    portfolio: Dict[str, float]
    positions_by_slot: Dict[str, int]
    physical_state: Dict[str, float]       # empty for pure financial agents
    curve: List[Dict[str, float | str | int]]
    spot_index: float
    spot_ret_20d: float
    spot_ret_60d: float
    realized_vol_20d: float
    fed_rate_public: float
    private_utilization_est: Optional[float]
    crunch_spread_usd: Optional[float]
    news_inbox: List[Dict[str, Any]]
    recent_memory: List[Dict[str, Any]]
    spot_ret_5d: float = 0.0
    retail_sentiment: float = 0.0
    market_participation: float = 1.0
    market_participation_floor: float = 1.0
    market_participation_ramp_days: int = 0
    exposure_spec: Dict[str, Any] = field(default_factory=dict)
    # v4 extensions (defaulted for full v3 compatibility)
    spread_curve: List[Dict[str, Any]] = field(default_factory=list)
    cot_summary: Optional[Dict[str, Any]] = None
    pnl_attribution: Dict[str, Any] = field(default_factory=dict)
    episodic_lessons: List[Dict[str, Any]] = field(default_factory=list)
    covenant_status: Dict[str, Any] = field(default_factory=dict)
    market_regime_stats: Dict[str, Any] = field(default_factory=dict)
    public_statements: List[Dict[str, Any]] = field(default_factory=list)
    prompt_profile: str = "v3"
    # v4.3 rich context extensions (all defaulted for backward compatibility)
    market_trajectory: List[Dict[str, Any]] = field(default_factory=list)
    cot_history: List[Dict[str, Any]] = field(default_factory=list)
    institutional_rules: Dict[str, Any] = field(default_factory=dict)
    corporate_financials: Dict[str, Any] = field(default_factory=dict)
    multigen_state: Dict[str, Any] = field(default_factory=dict)
    recent_liq_tape: List[Dict[str, Any]] = field(default_factory=list)


VALID_EXECUTION_STYLES = ("PASSIVE_LADDER", "TWAP_NORMAL", "AGGRESSIVE_IOC", "ICEBERG_STEALTH")
VALID_PREDATOR_MODES = ("STAND_ASIDE", "SQUEEZE_LONG", "SQUEEZE_SHORT", "FADE_POST_SQUEEZE")
VALID_CHEAP_TALK_STANCES = (
    "NONE",
    "SUPPLY_OK",
    "SUPPLY_TIGHT",
    "DEMAND_SURGE",
    "EFFICIENCY_BREAKTHROUGH",
    "EXPANSION_PAUSE",
)


@dataclass
class StrategyDirective:
    """Structured strategic output from the Slow-Layer Oracle, consumed by the Fast Layer."""
    target_ratio: float                    # Hedgers: hedge ratio [0.0, 1.25]; Speculators: bias [-1.0, 1.0]
    tenor_weights: Dict[str, float]        # weights across M1, M2, Q1, Q2, Q3 summing to 1.0
    curve_slope_bet: float = 0.0           # [-1.0, 1.0]: +1 steepener (long far / short near), -1 flattener
    execution_urgency: str = "NORMAL"      # PATIENT | NORMAL | URGENT
    risk_mode: str = "NEUTRAL"             # DEFENSIVE | NEUTRAL | OPPORTUNISTIC
    margin_buffer_ratio: float = 0.35      # target excess equity above IM
    capex_adjustment: float = 0.0          # [-0.5, 0.5] for Neoclouds
    confidence: float = 0.6                # [0.0, 1.0]
    rationale: str = ""
    source: str = "rule"                   # rule | llm | llm_cache | hydrogen | replay
    # v4 extensions (all defaulted so v3 code & tests remain 100% compatible)
    execution_style: str = "TWAP_NORMAL"
    spread_targets: Dict[str, float] = field(default_factory=dict)
    stop_loss_pct: float = 0.15
    demand_adjustment: float = 0.0         # [-0.35, 0.25] for AI Labs in D_FB
    public_statement: Optional[Dict[str, Any]] = None
    memory_lesson: str = ""
    predator_mode: str = "STAND_ASIDE"
    risk_override: Optional[Dict[str, Any]] = None
    kol_signal: Optional[Dict[str, Any]] = None
    giant_action: Optional[Dict[str, Any]] = None   # v4.3: dominant cloud giant manipulation payload (optional)

    def sanitized(self, is_hedger: bool) -> "StrategyDirective":
        lo, hi = (0.0, 1.25) if is_hedger else (-1.0, 1.0)
        try:
            tr_raw = float(self.target_ratio)
        except (TypeError, ValueError, OverflowError):
            tr_raw = 0.5 if is_hedger else 0.0
        if not isfinite(tr_raw):
            tr_raw = 0.5 if is_hedger else 0.0
        tr = max(lo, min(hi, tr_raw))

        tw_in = self.tenor_weights if isinstance(self.tenor_weights, dict) else {}
        raw_w = {}
        for s in TENOR_SLOTS:
            try:
                weight = float(tw_in.get(s, 0.0))
                raw_w[s] = max(0.0, weight) if isfinite(weight) else 0.0
            except (TypeError, ValueError, OverflowError):
                raw_w[s] = 0.0
        total = sum(raw_w.values())
        if not isfinite(total) or total <= 1e-9:
            weights = {"M1": 0.15, "M2": 0.30, "Q1": 0.30, "Q2": 0.15, "Q3": 0.10}
        elif abs(total - 1.0) <= 1e-12:
            weights = raw_w
        else:
            weights = {s: v / total for s, v in raw_w.items()}

        urg = str(self.execution_urgency or "NORMAL").upper()
        if urg not in ("PATIENT", "NORMAL", "URGENT"):
            urg = "NORMAL"
        rm = str(self.risk_mode or "NEUTRAL").upper()
        if rm not in ("DEFENSIVE", "NEUTRAL", "OPPORTUNISTIC"):
            rm = "NEUTRAL"

        es = str(self.execution_style or "TWAP_NORMAL").upper()
        if es not in VALID_EXECUTION_STYLES:
            es = "PASSIVE_LADDER" if urg == "PATIENT" else ("AGGRESSIVE_IOC" if urg == "URGENT" else "TWAP_NORMAL")

        pm = str(self.predator_mode or "STAND_ASIDE").upper()
        if pm not in VALID_PREDATOR_MODES:
            pm = "STAND_ASIDE"

        st_clean: Dict[str, float] = {}
        if isinstance(self.spread_targets, dict):
            for raw_pid, raw_v in self.spread_targets.items():
                pid = str(raw_pid).strip().upper()
                if is_valid_spread_target_key(pid):
                    try:
                        val = float(raw_v)
                        if isfinite(val) and abs(val) > 1e-6:
                            st_clean[pid] = max(-1.0, min(1.0, val))
                    except (TypeError, ValueError, OverflowError):
                        pass

        def _flt(val: Any, default: float, vlo: float, vhi: float) -> float:
            try:
                x = float(val)
                if not isfinite(x):
                    return default
                return max(vlo, min(vhi, x))
            except (TypeError, ValueError, OverflowError):
                return default

        pub_stmt = None
        if isinstance(self.public_statement, dict):
            stance = str(self.public_statement.get("stance", "NONE")).upper()
            if stance in VALID_CHEAP_TALK_STANCES and stance != "NONE":
                intensity = _flt(self.public_statement.get("intensity", 0.5), 0.5, 0.1, 1.0)
                pub_stmt = {"stance": stance, "intensity": round(intensity, 2)}

        risk_ov = None
        if isinstance(self.risk_override, dict):
            halted_raw = self.risk_override.get("halted_slots", [])
            # v4.1/v4.3 governance guardrail: NEVER halt M1 (exchange benchmark & convergence anchor), max 1 non-front slot token
            halted: List[str] = []
            if isinstance(halted_raw, list):
                for raw_s in halted_raw:
                    st_tok = str(raw_s).strip().upper()
                    if is_syntactic_slot_token(st_tok) and st_tok not in ("M1", "G1_M1", "G2_M1"):
                        halted.append(st_tok)
                        break
            risk_ov = {
                "spread_mult": round(_flt(self.risk_override.get("spread_mult", 1.0), 1.0, 0.9, 2.0), 3),
                "size_mult": round(_flt(self.risk_override.get("size_mult", 1.0), 1.0, 0.45, 1.3), 3),
                "inventory_cap_mult": round(_flt(self.risk_override.get("inventory_cap_mult", 1.0), 1.0, 0.50, 1.2), 3),
                "halted_slots": halted,
            }

        kol_sig = None
        if isinstance(self.kol_signal, dict):
            tslot = str(self.kol_signal.get("target_slot", "M1")).strip().upper()
            if not is_syntactic_slot_token(tslot):
                tslot = "M1"
            kol_sig = {
                "sentiment_call": round(_flt(self.kol_signal.get("sentiment_call", 0.0), 0.0, -1.0, 1.0), 3),
                "target_slot": tslot,
                "virality": round(_flt(self.kol_signal.get("virality", 0.5), 0.5, 0.0, 1.0), 3),
                "narrative_tag": str(self.kol_signal.get("narrative_tag", ""))[:120],
            }

        giant_act = None
        if isinstance(self.giant_action, dict):
            giant_act = {
                "spot_quote_skew": round(_flt(self.giant_action.get("spot_quote_skew", 0.0), 0.0, -0.25, 0.25), 3),
                "capacity_withholding": round(_flt(self.giant_action.get("capacity_withholding", 0.0), 0.0, 0.0, 0.25), 3),
            }

        return StrategyDirective(
            target_ratio=tr,
            tenor_weights=weights,
            curve_slope_bet=_flt(self.curve_slope_bet, 0.0, -1.0, 1.0),
            execution_urgency=urg,
            risk_mode=rm,
            margin_buffer_ratio=_flt(self.margin_buffer_ratio, 0.35, 0.15, 1.20),
            capex_adjustment=_flt(self.capex_adjustment, 0.0, -0.5, 0.5),
            confidence=_flt(self.confidence, 0.6, 0.0, 1.0),
            rationale=str(self.rationale or "")[:900],
            source=self.source,
            execution_style=es,
            spread_targets=st_clean,
            stop_loss_pct=_flt(self.stop_loss_pct, 0.15, 0.03, 0.35),
            demand_adjustment=_flt(self.demand_adjustment, 0.0, -0.35, 0.25),
            public_statement=pub_stmt,
            memory_lesson=str(self.memory_lesson or "")[:360],
            predator_mode=pm,
            risk_override=risk_ov,
            kol_signal=kol_sig,
            giant_action=giant_act,
        )
