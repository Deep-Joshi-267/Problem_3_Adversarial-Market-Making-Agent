"""Adversarial market simulator for benchmarking and stress-testing."""

from dataclasses import dataclass
import math
import random
from src.models import Fill, MarketTick, PortfolioState, Quote, RiskConfig, Side
from src.strategy import AdversarialMarketMaker


@dataclass(frozen=True)
class SimulationResult:
    """Summary metrics from a simulation run."""

    steps: int
    total_fills: int
    toxic_fills: int
    final_pnl: float
    max_drawdown: float
    sharpe_ratio: float
    final_inventory: float
    halted: bool


class AdversarialMarketSimulator:
    """
    Simulates a limit-order-book mid-price process with:
      - Diffusion volatility
      - Periodic toxic/informed order-flow bursts (adverse selection)
      - Random noise trader arrivals
    """

    def __init__(self, seed: int = 42, initial_mid: float = 100.0, base_vol: float = 0.15) -> None:
        self.rng = random.Random(seed)
        self.initial_mid = initial_mid
        self.base_vol = base_vol

    def run(
        self,
        agent: AdversarialMarketMaker,
        steps: int = 1000,
        toxic_burst_prob: float = 0.08,
    ) -> SimulationResult:
        """Execute end-to-end simulation and return performance metrics."""
        portfolio = PortfolioState()
        mid = self.initial_mid
        equity_curve: list[float] = [0.0]
        max_dd = 0.0
        last_side: Side | None = None
        last_size = 0.0
        toxic_regime_remaining = 0
        toxic_direction = Side.BUY

        for step in range(steps):
            if toxic_regime_remaining == 0 and self.rng.random() < toxic_burst_prob:
                toxic_regime_remaining = self.rng.randint(5, 15)
                toxic_direction = Side.BUY if self.rng.random() < 0.5 else Side.SELL

            is_toxic_step = toxic_regime_remaining > 0
            if is_toxic_step:
                toxic_regime_remaining -= 1
                drift = 0.08 if toxic_direction == Side.BUY else -0.08
                mid = max(1.0, mid + drift + self.rng.gauss(0.0, self.base_vol * 0.5))
            else:
                mid = max(1.0, mid + self.rng.gauss(0.0, self.base_vol * 0.35))

            tick = MarketTick(
                step=step,
                mid_price=round(mid, 4),
                volatility=self.base_vol * (1.8 if is_toxic_step else 1.0),
                last_trade_side=last_side,
                last_trade_size=last_size,
            )

            quote = agent.generate_quote(tick, portfolio)
            if quote is not None:
                self._simulate_fills(step, mid, quote, portfolio, is_toxic_step, toxic_direction)
                if portfolio.fills and portfolio.fills[-1].step == step:
                    last_fill = portfolio.fills[-1]
                    last_side = Side.SELL if last_fill.side == Side.BUY else Side.BUY
                    last_size = last_fill.size
                else:
                    last_side = None
                    last_size = 0.0

            equity = portfolio.mark_to_market(mid)
            equity_curve.append(equity)
            max_dd = max(max_dd, portfolio.drawdown(mid))

        returns = [equity_curve[i] - equity_curve[i - 1] for i in range(1, len(equity_curve))]
        mean_r = sum(returns) / len(returns) if returns else 0.0
        var_r = sum((r - mean_r) ** 2 for r in returns) / len(returns) if returns else 0.0
        std_r = math.sqrt(var_r)
        sharpe = (mean_r / std_r) * math.sqrt(steps) if std_r > 1e-12 else 0.0

        toxic_fills = sum(1 for f in portfolio.fills if f.is_toxic)
        return SimulationResult(
            steps=steps,
            total_fills=len(portfolio.fills),
            toxic_fills=toxic_fills,
            final_pnl=round(equity_curve[-1], 4),
            max_drawdown=round(max_dd, 4),
            sharpe_ratio=round(sharpe, 4),
            final_inventory=round(portfolio.inventory, 4),
            halted=portfolio.halted,
        )

    def _simulate_fills(
        self,
        step: int,
        mid: float,
        quote: Quote,
        portfolio: PortfolioState,
        is_toxic: bool,
        toxic_direction: Side,
    ) -> None:
        """Probabilistic fill model: tighter spreads fill more often; toxic flow hits one side."""
        if is_toxic:
            # Informed trader lifts ask on BUY burst or hits bid on SELL burst
            if toxic_direction == Side.BUY and quote.ask_size > 0 and (quote.ask_price - mid) < 0.25:
                portfolio.apply_fill(
                    Fill(step=step, side=Side.SELL, price=quote.ask_price, size=quote.ask_size, is_toxic=True),
                    mid,
                )
            elif toxic_direction == Side.SELL and quote.bid_size > 0 and (mid - quote.bid_price) < 0.25:
                portfolio.apply_fill(
                    Fill(step=step, side=Side.BUY, price=quote.bid_price, size=quote.bid_size, is_toxic=True),
                    mid,
                )
            return

        bid_dist = max(0.01, mid - quote.bid_price)
        ask_dist = max(0.01, quote.ask_price - mid)
        p_bid = min(0.65, 0.05 / bid_dist)
        p_ask = min(0.65, 0.05 / ask_dist)

        if quote.bid_size > 0 and self.rng.random() < p_bid:
            portfolio.apply_fill(
                Fill(step=step, side=Side.BUY, price=quote.bid_price, size=quote.bid_size),
                mid,
            )
        if quote.ask_size > 0 and self.rng.random() < p_ask:
            portfolio.apply_fill(
                Fill(step=step, side=Side.SELL, price=quote.ask_price, size=quote.ask_size),
                mid,
            )
