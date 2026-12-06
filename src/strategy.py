"""Adversarial-resilient Avellaneda-Stoikov market-making strategy."""

import math
from src.models import MarketTick, PortfolioState, Quote, RiskConfig
from src.toxic_flow import ToxicFlowDetector


class AdversarialMarketMaker:
    """
    Market-making agent combining:
      - Avellaneda-Stoikov reservation price & optimal spread
      - Real-time toxic-flow spread widening & size throttling
      - Hard inventory & drawdown circuit breakers
    """

    def __init__(
        self,
        config: RiskConfig | None = None,
        detector: ToxicFlowDetector | None = None,
        horizon_steps: int = 1000,
    ) -> None:
        self.config = config or RiskConfig()
        self.detector = detector or ToxicFlowDetector()
        self.horizon_steps = max(1, horizon_steps)

    def _round_tick(self, price: float) -> float:
        tick = self.config.tick_size
        return round(round(price / tick) * tick, 8)

    def generate_quote(
        self, tick: MarketTick, portfolio: PortfolioState
    ) -> Quote | None:
        """
        Compute two-sided quote for the current tick.
        Returns None if the portfolio circuit breaker is triggered.
        """
        toxicity = self.detector.update(tick)

        if portfolio.halted or portfolio.drawdown(tick.mid_price) >= self.config.max_drawdown:
            portfolio.halted = True
            return None

        tau = max(0.01, (self.horizon_steps - (tick.step % self.horizon_steps)) / self.horizon_steps)
        gamma = self.config.risk_aversion
        sigma = max(tick.volatility, 1e-4)
        kappa = self.config.order_book_liquidity

        # Avellaneda-Stoikov reservation price: r = s - q * gamma * sigma^2 * tau
        reservation_price = tick.mid_price - portfolio.inventory * gamma * (sigma ** 2) * tau

        # Optimal half-spread: delta = 0.5 * gamma * sigma^2 * tau + (1 / gamma) * ln(1 + gamma / kappa)
        base_half_spread = (
            0.5 * gamma * (sigma ** 2) * tau + (1.0 / gamma) * math.log(1.0 + gamma / kappa)
        )

        # Widen spread dynamically under toxic order flow
        toxicity_factor = 1.0 + (self.config.toxicity_spread_multiplier - 1.0) * toxicity
        half_spread = base_half_spread * toxicity_factor
        half_spread = max(self.config.min_half_spread, min(self.config.max_half_spread, half_spread))

        raw_bid = max(self.config.tick_size, reservation_price - half_spread)
        raw_ask = max(raw_bid + self.config.tick_size, reservation_price + half_spread)

        bid_price = self._round_tick(raw_bid)
        ask_price = self._round_tick(raw_ask)
        if bid_price >= ask_price:
            ask_price = self._round_tick(bid_price + self.config.tick_size)

        # Enforce hard inventory limits by zeroing the offending side
        inv_ratio = portfolio.inventory / self.config.max_inventory
        size_throttle = max(0.25, 1.0 - 0.6 * toxicity)
        base_size = self.config.base_order_size * size_throttle

        bid_size = 0.0 if portfolio.inventory >= self.config.max_inventory else round(
            base_size * max(0.1, 1.0 - max(0.0, inv_ratio)), 4
        )
        ask_size = 0.0 if portfolio.inventory <= -self.config.max_inventory else round(
            base_size * max(0.1, 1.0 + min(0.0, inv_ratio)), 4
        )

        return Quote(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=bid_size,
            ask_size=ask_size,
        )
