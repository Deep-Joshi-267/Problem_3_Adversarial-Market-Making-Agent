"""Core system invariant tests (no crossed quotes, strict bounds, accounting parity)."""

import math
import pytest
from src.models import Fill, MarketTick, PortfolioState, Quote, RiskConfig, Side
from src.strategy import AdversarialMarketMaker


def test_quote_never_crossed_or_non_positive() -> None:
    agent = AdversarialMarketMaker()
    portfolio = PortfolioState()
    for inv in (-50.0, -10.0, 0.0, 10.0, 50.0):
        portfolio.inventory = inv
        tick = MarketTick(step=1, mid_price=0.05, volatility=0.5)
        quote = agent.generate_quote(tick, portfolio)
        assert quote is not None
        assert quote.bid_price > 0
        assert quote.ask_price > quote.bid_price
        assert math.isfinite(quote.bid_price) and math.isfinite(quote.ask_price)


def test_inventory_hard_limits_zero_offending_side() -> None:
    cfg = RiskConfig(max_inventory=20.0)
    agent = AdversarialMarketMaker(config=cfg)
    tick = MarketTick(step=5, mid_price=100.0, volatility=0.1)

    long_port = PortfolioState(inventory=20.0)
    q_long = agent.generate_quote(tick, long_port)
    assert q_long is not None
    assert q_long.bid_size == 0.0
    assert q_long.ask_size > 0.0

    short_port = PortfolioState(cash=2000.0, inventory=-20.0)
    q_short = agent.generate_quote(tick, short_port)
    assert q_short is not None
    assert q_short.ask_size == 0.0
    assert q_short.bid_size > 0.0


def test_mark_to_market_accounting_parity() -> None:
    p = PortfolioState()
    p.apply_fill(Fill(step=1, side=Side.BUY, price=99.0, size=2.0), mid_price=100.0)
    p.apply_fill(Fill(step=2, side=Side.SELL, price=101.0, size=2.0), mid_price=100.0)
    assert p.inventory == 0.0
    assert math.isclose(p.mark_to_market(100.0), 4.0, rel_tol=1e-9)


def test_invalid_market_tick_rejected() -> None:
    with pytest.raises(ValueError):
        MarketTick(step=0, mid_price=-1.0, volatility=0.1)
    with pytest.raises(ValueError):
        Quote(bid_price=101.0, ask_price=100.0, bid_size=1.0, ask_size=1.0)
