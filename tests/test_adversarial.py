"""Adversarial and stress-regime tests."""

from src.models import MarketTick, PortfolioState, RiskConfig, Side
from src.simulator import AdversarialMarketSimulator
from src.strategy import AdversarialMarketMaker


def test_toxic_flow_widens_spread_and_throttles_size() -> None:
    agent_calm = AdversarialMarketMaker(config=RiskConfig(toxicity_spread_multiplier=3.0))
    agent_toxic = AdversarialMarketMaker(config=RiskConfig(toxicity_spread_multiplier=3.0))

    p1, p2 = PortfolioState(), PortfolioState()
    q_calm = agent_calm.generate_quote(
        MarketTick(step=0, mid_price=100.0, volatility=0.15), p1
    )

    q_toxic = None
    for i in range(15):
        tick = MarketTick(
            step=i,
            mid_price=100.0 + i * 0.05,
            volatility=0.15,
            last_trade_side=Side.BUY,
            last_trade_size=5.0,
        )
        q_toxic = agent_toxic.generate_quote(tick, p2)

    assert q_calm is not None and q_toxic is not None
    calm_spread = q_calm.ask_price - q_calm.bid_price
    toxic_spread = q_toxic.ask_price - q_toxic.bid_price
    assert toxic_spread > calm_spread
    assert q_toxic.bid_size < q_calm.bid_size


def test_drawdown_circuit_breaker_halts_quoting() -> None:
    cfg = RiskConfig(max_drawdown=50.0)
    agent = AdversarialMarketMaker(config=cfg)
    portfolio = PortfolioState(cash=-100.0, inventory=0.0, peak_equity=0.0)
    quote = agent.generate_quote(MarketTick(step=1, mid_price=100.0, volatility=0.1), portfolio)
    assert quote is None
    assert portfolio.halted is True


def test_end_to_end_adversarial_simulation_completes() -> None:
    sim = AdversarialMarketSimulator(seed=123)
    agent = AdversarialMarketMaker()
    res = sim.run(agent=agent, steps=500, toxic_burst_prob=0.15)
    assert res.steps == 500
    assert res.total_fills > 0
    assert abs(res.final_inventory) <= agent.config.max_inventory + 5.0
