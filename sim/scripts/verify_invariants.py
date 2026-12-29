"""Standalone heavy invariant & stress verification for Exchange + LOB + ADL + InfoBus causality."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cortex_sim.calendar import TradingCalendar
from cortex_sim.exchange import Exchange, ExchangeConfig
from cortex_sim.types import OrderType, Side, usd_to_micro


def run_fuzz(n_orders: int = 20_000, seed: int = 20261218) -> None:
    cal = TradingCalendar()
    ex = Exchange(cal, ExchangeConfig(init_insurance_fund_usd=50_000.0))
    rng = np.random.default_rng(seed)
    agents = [f"F{i:02d}" for i in range(24)]
    for a in agents:
        ex.register_account(a, float(rng.uniform(12_000.0, 200_000.0)))
    syms = cal.active_symbols(10)
    for s in syms:
        ex.list_contract(cal.contracts[s], usd_to_micro(3.20))

    trades_cnt = 0
    for i in range(1, n_orders + 1):
        a = agents[int(rng.integers(0, len(agents)))]
        s = syms[int(rng.integers(0, len(syms)))]
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        ot = [OrderType.LIMIT, OrderType.IOC, OrderType.POST_ONLY, OrderType.MARKET][int(rng.integers(0, 4))]
        mid = ex.books[s].mark_price / 1_000_000.0
        p = usd_to_micro(max(0.20, mid + float(rng.normal(0.0, 0.14))))
        qty = int(rng.integers(1, 20))
        _, trs = ex.submit_order(a, s, side, qty, ot, price=p)
        trades_cnt += len(trs)
        if i % 250 == 0:
            ex.check_liquidations()
            ex.assert_conservation(f"i={i} after liq")
        if i % 1000 == 0:
            ex.end_of_day_mtm()
            ex.assert_conservation(f"i={i} after mtm")
        if i % 2500 == 0:
            # Verify open interest symmetry: sum(long) == sum(short) for every symbol
            for sym in ex.books:
                net = sum(acc.qty(sym) for acc in ex.accounts.values())
                assert net == 0, f"Net OI nonzero on {sym}: {net}"

    # Settle all remaining contracts with synthetic jump
    for sym in list(ex.books.keys()):
        ex.settle_expiring_contract(sym, usd_to_micro(float(rng.uniform(2.0, 4.8))))
    ex.assert_conservation("after all expiries")
    print(f"PASS: {n_orders:,} fuzz orders, {trades_cnt:,} trades, {len(ex.liquidations)} liquidations, err=0 micro-USD")


if __name__ == "__main__":
    run_fuzz()
