"""Core domain models and risk configuration for the market-making agent."""

from dataclasses import dataclass, field
from enum import Enum
import math


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class MarketTick:
    """Snapshot of market state at a discrete simulation step."""

    step: int
    mid_price: float
    volatility: float
    last_trade_side: Side | None = None
    last_trade_size: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.mid_price) or self.mid_price <= 0:
            raise ValueError(f"mid_price must be finite and > 0, got {self.mid_price}")
        if not math.isfinite(self.volatility) or self.volatility < 0:
            raise ValueError(f"volatility must be finite and >= 0, got {self.volatility}")
        if not math.isfinite(self.last_trade_size) or self.last_trade_size < 0:
            raise ValueError(f"last_trade_size must be finite and >= 0, got {self.last_trade_size}")


@dataclass(frozen=True)
class Quote:
    """Two-sided limit order quote."""

    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float

    def __post_init__(self) -> None:
        for name, val in (
            ("bid_price", self.bid_price),
            ("ask_price", self.ask_price),
            ("bid_size", self.bid_size),
            ("ask_size", self.ask_size),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if self.bid_price <= 0 or self.ask_price <= 0:
            raise ValueError("Quote prices must be strictly positive")
        if self.bid_price >= self.ask_price:
            raise ValueError(f"Crossed or locked quote: bid={self.bid_price} >= ask={self.ask_price}")
        if self.bid_size < 0 or self.ask_size < 0:
            raise ValueError("Quote sizes must be non-negative")


@dataclass(frozen=True)
class Fill:
    """Executed trade fill against one side of the agent's quote."""

    step: int
    side: Side
    price: float
    size: float
    is_toxic: bool = False


@dataclass(frozen=True)
class RiskConfig:
    """Hard risk and strategy parameters."""

    max_inventory: float = 50.0
    max_drawdown: float = 500.0
    base_order_size: float = 1.0
    tick_size: float = 0.01
    risk_aversion: float = 0.1
    order_book_liquidity: float = 1.5
    min_half_spread: float = 0.02
    max_half_spread: float = 2.50
    toxicity_spread_multiplier: float = 3.0


@dataclass
class PortfolioState:
    """Mutable portfolio state tracked with strict accounting invariants."""

    cash: float = 0.0
    inventory: float = 0.0
    realized_pnl: float = 0.0
    peak_equity: float = 0.0
    halted: bool = False
    fills: list[Fill] = field(default_factory=list)

    def mark_to_market(self, mid_price: float) -> float:
        """Compute total equity = cash + inventory * mid_price."""
        return self.cash + self.inventory * mid_price

    def apply_fill(self, fill: Fill, mid_price: float) -> None:
        """Update cash and inventory on a fill and refresh peak equity."""
        if fill.side == Side.BUY:
            self.cash -= fill.price * fill.size
            self.inventory += fill.size
        else:
            self.cash += fill.price * fill.size
            self.inventory -= fill.size
        self.fills.append(fill)
        equity = self.mark_to_market(mid_price)
        if equity > self.peak_equity:
            self.peak_equity = equity

    def drawdown(self, mid_price: float) -> float:
        """Current drawdown from peak equity (>= 0)."""
        return max(0.0, self.peak_equity - self.mark_to_market(mid_price))
