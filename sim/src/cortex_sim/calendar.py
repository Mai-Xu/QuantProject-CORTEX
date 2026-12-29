"""Trading calendar (2023-2026) with configurable term-structure cadence & dual-generation split listing."""

from __future__ import annotations

import datetime as dt
from bisect import bisect_left, bisect_right
from typing import Dict, List, Tuple

from .types import ContractSpec, TENOR_SLOTS, VALID_LISTING_MODES

QUARTER_MONTHS = (3, 6, 9, 12)


def add_months(year: int, month: int, delta: int) -> Tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta
    return total // 12, (total % 12) + 1


def third_friday(year: int, month: int) -> dt.date:
    first = dt.date(year, month, 1)
    # Monday=0 ... Friday=4
    offset = (4 - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 14)


def make_symbol(year: int, month: int, prefix: str = "CX") -> str:
    return f"{prefix}{year % 100:02d}{month:02d}"


def five_contract_months(front_year: int, front_month: int) -> List[Tuple[int, int]]:
    """Return 5 (year, month) tuples: M1, M2, and next 3 distinct quarterly months strictly after M2."""
    m1 = (front_year, front_month)
    m2 = add_months(front_year, front_month, 1)
    quarters: List[Tuple[int, int]] = []
    cur = add_months(m2[0], m2[1], 1)
    while len(quarters) < 3:
        if cur[1] in QUARTER_MONTHS:
            quarters.append(cur)
        cur = add_months(cur[0], cur[1], 1)
    return [m1, m2, *quarters]


def sparse_quarterly_24m_months(front_year: int, front_month: int) -> Tuple[List[str], List[Tuple[int, int]]]:
    """CORTEX sparse 1-27m curve: front M1, M2 + 8 consecutive quarterlies Q1..Q8 (monotonic roll, zero parity jumps)."""
    m1 = (front_year, front_month)
    m2 = add_months(front_year, front_month, 1)
    quarters: List[Tuple[int, int]] = []
    cur = add_months(m2[0], m2[1], 1)
    while len(quarters) < 8:
        if cur[1] in QUARTER_MONTHS:
            quarters.append(cur)
        cur = add_months(cur[0], cur[1], 1)
    slots = ["M1", "M2", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]
    months = [m1, m2, *quarters]
    return slots, months


def dense_monthly_24m_months(front_year: int, front_month: int) -> Tuple[List[str], List[Tuple[int, int]]]:
    """Control schedule: 24 consecutive monthly contracts (M1..M24) spanning the exact same 1-24m horizon."""
    slots = [f"M{i}" for i in range(1, 25)]
    months = [add_months(front_year, front_month, i) for i in range(24)]
    return slots, months


class TradingCalendar:
    """Weekday trading calendar with deterministic 3rd-Friday expiry and configurable contract listing cadence."""

    def __init__(
        self,
        start_date: dt.date = dt.date(2023, 1, 2),
        end_date: dt.date = dt.date(2026, 12, 31),
        listing_mode: str = "classic_5",
        split_gpu_models: bool = False,
    ) -> None:
        if start_date > end_date:
            raise ValueError("start_date must be on or before end_date")
        if listing_mode not in VALID_LISTING_MODES:
            raise ValueError(f"Unknown listing_mode={listing_mode!r}; expected one of {VALID_LISTING_MODES}")
        self.listing_mode = listing_mode
        self.split_gpu_models = bool(split_gpu_models)

        # Generate a 4-year buffer so 24-36m far-quarterly expiry_day_idx is always exact.
        all_days: List[dt.date] = []
        d = start_date
        buf_end = dt.date(end_date.year + 4, 12, 31)
        while d <= buf_end:
            if d.weekday() < 5:
                all_days.append(d)
            d += dt.timedelta(days=1)

        self.all_dates: List[dt.date] = all_days
        self.date_to_idx: Dict[dt.date, int] = {day: i for i, day in enumerate(all_days)}
        self.num_days: int = sum(1 for day in all_days if day <= end_date)
        if not self.num_days:
            raise ValueError("The calendar interval contains no trading sessions")
        self.sim_dates: List[dt.date] = all_days[: self.num_days]

        self._expiry_cache: Dict[Tuple[int, int], int] = {}
        self.contracts: Dict[str, ContractSpec] = {}
        self.active_by_day: List[List[str]] = []
        self.listed_on_day: Dict[int, List[str]] = {}
        self.expiring_on_day: Dict[int, List[str]] = {}
        self.slot_names: Tuple[str, ...] = self._resolve_slot_names()
        self._build_schedule()

    def _resolve_slot_names(self) -> Tuple[str, ...]:
        if self.listing_mode == "classic_5":
            base = list(TENOR_SLOTS)
        elif self.listing_mode == "sparse_quarterly_24m":
            base = ["M1", "M2", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]
        else:
            base = [f"M{i}" for i in range(1, 25)]
        if self.split_gpu_models:
            return tuple([f"G1_{s}" for s in base] + [f"G2_{s}" for s in base])
        return tuple(base)

    def expiry_idx(self, year: int, month: int) -> int:
        key = (year, month)
        if key not in self._expiry_cache:
            tf = third_friday(year, month)
            if tf > self.all_dates[-1]:
                raise ValueError(f"Expiry {tf} is beyond the calendar buffer")
            self._expiry_cache[key] = bisect_right(self.all_dates, tf) - 1
        return self._expiry_cache[key]

    def _months_for_front(self, fy: int, fm: int) -> List[Tuple[int, int]]:
        if self.listing_mode == "classic_5":
            return five_contract_months(fy, fm)
        if self.listing_mode == "sparse_quarterly_24m":
            _, months = sparse_quarterly_24m_months(fy, fm)
            return months
        _, months = dense_monthly_24m_months(fy, fm)
        return months

    def _build_schedule(self) -> None:
        seen_first_day: Dict[str, int] = {}
        suites = [("CG1_", "GEN1"), ("CG2_", "GEN2")] if self.split_gpu_models else [("CX", "UNIFIED")]
        expected_n = len(self.slot_names)
        for day_idx, cur_date in enumerate(self.sim_dates):
            fy, fm = cur_date.year, cur_date.month
            if day_idx > self.expiry_idx(fy, fm):
                fy, fm = add_months(fy, fm, 1)
            months = self._months_for_front(fy, fm)
            syms: List[str] = []
            for sym_pref, asset_cls in suites:
                for y, m in months:
                    sym = make_symbol(y, m, prefix=sym_pref)
                    syms.append(sym)
                    if sym not in seen_first_day:
                        seen_first_day[sym] = day_idx
                        exp_i = self.expiry_idx(y, m)
                        self.contracts[sym] = ContractSpec(
                            symbol=sym,
                            year=y,
                            month=m,
                            list_day_idx=day_idx,
                            expiry_day_idx=exp_i,
                            is_quarterly=(m in QUARTER_MONTHS),
                            asset_class=asset_cls,
                        )
                        self.listed_on_day.setdefault(day_idx, []).append(sym)
                        if exp_i < self.num_days:
                            self.expiring_on_day.setdefault(exp_i, []).append(sym)
            assert len(syms) == expected_n and len(set(syms)) == expected_n
            self.active_by_day.append(syms)

    def date_str(self, day_idx: int) -> str:
        return self.all_dates[day_idx].isoformat()

    def date_to_sim_idx(self, iso_date: str) -> int:
        target = dt.date.fromisoformat(iso_date)
        return bisect_left(self.all_dates, target)

    def active_symbols(self, day_idx: int) -> List[str]:
        return self.active_by_day[day_idx]

    def slot_map(self, day_idx: int) -> Tuple[Dict[str, str], Dict[str, str]]:
        syms = self.active_by_day[day_idx]
        s2sym = dict(zip(self.slot_names, syms))
        sym2s = dict(zip(syms, self.slot_names))
        return s2sym, sym2s

    def front_symbol(self, day_idx: int) -> str:
        return self.active_by_day[day_idx][0]

    def dte(self, symbol: str, day_idx: int) -> int:
        return self.contracts[symbol].expiry_day_idx - day_idx

    def is_roll_window(self, day_idx: int, window: int = 5) -> bool:
        m1 = self.active_by_day[day_idx][0]
        return 0 <= self.dte(m1, day_idx) <= window

    def is_month_review(self, day_idx: int) -> bool:
        return day_idx > 0 and day_idx % 21 == 0
