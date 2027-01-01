"""Slow-layer Crisis Risk Officers for Market Makers and Arbitrageurs (event-driven governance)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..exchange import Exchange
from ..types import AgentRole, MarketSnapshot, StrategyDirective, TENOR_SLOTS, resolve_halted_slots_for_active
from .base import BaseAgent


class CrisisRiskOfficerAgent(BaseAgent):
    """Non-trading slow-layer governance desk that wakes ONLY during severe market stress to adjust MM/Arb risk."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        persona: str,
        target_role: AgentRole,   # AgentRole.MARKET_MAKER or AgentRole.ARBITRAGEUR
        rng: np.random.Generator,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.RISK_OFFICER,
            persona=persona,
            init_futures_cash=0.0,
            rng=rng,
            is_strategic=True,
        )
        self.target_role = target_role
        self.directive = StrategyDirective(
            target_ratio=0.0,
            tenor_weights={"M1": 0.2, "M2": 0.2, "Q1": 0.2, "Q2": 0.2, "Q3": 0.2},
            risk_override={"spread_mult": 1.0, "size_mult": 1.0, "inventory_cap_mult": 1.0, "halted_slots": []},
        )
        self.override_expiry_day: int = -1
        self.last_crisis_wakeup_day: int = -99

    def act(self, exchange: Exchange, snap: MarketSnapshot) -> None:
        # Governance officer never submits trades directly
        return

    def active_override(self, day_idx: int, active_slots: Optional[Sequence[str]] = None) -> Dict[str, object]:
        """Return currently effective risk override, auto-reverting to neutral after expiry (prevents liquidity death spiral)."""
        if day_idx > self.override_expiry_day or not self.directive.risk_override:
            return {"spread_mult": 1.0, "size_mult": 1.0, "inventory_cap_mult": 1.0, "halted_slots": []}
        ov = dict(self.directive.risk_override)
        # v4.1/v4.3 strict non-deadlock bounds: NEVER halt M1 (and never halt M1/M2 for arbitrageurs!)
        slots = tuple(active_slots) if active_slots else TENOR_SLOTS
        halted = resolve_halted_slots_for_active(
            ov.get("halted_slots", []) if isinstance(ov.get("halted_slots"), list) else [],
            slots,
            forbid_second_slot=(self.target_role is AgentRole.ARBITRAGEUR),
        )
        ov["halted_slots"] = halted
        ov["spread_mult"] = max(0.9, min(2.0, float(ov.get("spread_mult", 1.0))))
        ov["size_mult"] = max(0.45, min(1.3, float(ov.get("size_mult", 1.0))))
        ov["inventory_cap_mult"] = max(0.50, min(1.2, float(ov.get("inventory_cap_mult", 1.0))))
        return ov

    def apply_new_directive(self, day_idx: int, directive: StrategyDirective) -> None:
        self.directive = directive
        self.last_crisis_wakeup_day = day_idx
        # Auto-expire crisis override after 3 trading days (prevents multi-week liquidity starvation)
        self.override_expiry_day = day_idx + 3
