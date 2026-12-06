"""Adverse-selection and toxic order-flow detector."""

from collections import deque
from src.models import MarketTick, Side


class ToxicFlowDetector:
    """
    Estimates real-time order-flow toxicity in [0.0, 1.0] using:
      1. Signed volume imbalance EWMA (directional persistence).
      2. Rolling VPIN-style absolute imbalance over a fixed trade window.
      3. Short-horizon price-impact correlation (fills followed by adverse moves).
    """

    def __init__(self, window: int = 20, ewma_alpha: float = 0.25) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        if not 0 < ewma_alpha <= 1:
            raise ValueError("ewma_alpha must be in (0, 1]")
        self.window = window
        self.ewma_alpha = ewma_alpha
        self._signed_ewma: float = 0.0
        self._signed_window: deque[float] = deque(maxlen=window)
        self._volume_window: deque[float] = deque(maxlen=window)
        self._prev_mid: float | None = None
        self._adverse_ewma: float = 0.0

    def update(self, tick: MarketTick) -> float:
        """Ingest a market tick and return updated toxicity score in [0.0, 1.0]."""
        signed_vol = 0.0
        if tick.last_trade_side is not None and tick.last_trade_size > 0:
            sign = 1.0 if tick.last_trade_side == Side.BUY else -1.0
            signed_vol = sign * tick.last_trade_size
            self._signed_ewma = (
                self.ewma_alpha * sign + (1.0 - self.ewma_alpha) * self._signed_ewma
            )
            self._signed_window.append(signed_vol)
            self._volume_window.append(tick.last_trade_size)

            if self._prev_mid is not None:
                price_move = tick.mid_price - self._prev_mid
                # Positive when buyer-initiated trades coincide with upward moves (informed flow)
                adverse_signal = 1.0 if (sign * price_move) > 0 else 0.0
                self._adverse_ewma = (
                    self.ewma_alpha * adverse_signal
                    + (1.0 - self.ewma_alpha) * self._adverse_ewma
                )

        self._prev_mid = tick.mid_price
        return self.toxicity_score

    @property
    def toxicity_score(self) -> float:
        """Composite toxicity score bounded in [0.0, 1.0]."""
        total_vol = sum(self._volume_window)
        vpin = abs(sum(self._signed_window)) / total_vol if total_vol > 0 else 0.0
        directional = abs(self._signed_ewma)
        raw = 0.45 * vpin + 0.35 * directional + 0.20 * self._adverse_ewma
        return max(0.0, min(1.0, raw))
