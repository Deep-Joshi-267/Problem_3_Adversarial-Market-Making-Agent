"""CLI entrypoint for end-to-end Adversarial Market-Making evaluation."""

import time
from src.models import RiskConfig
from src.simulator import AdversarialMarketSimulator
from src.strategy import AdversarialMarketMaker


def main() -> None:
    start = time.perf_counter()
    sim = AdversarialMarketSimulator(seed=42, initial_mid=100.0, base_vol=0.15)
    agent = AdversarialMarketMaker(config=RiskConfig())
    result = sim.run(agent=agent, steps=2000, toxic_burst_prob=0.10)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    print("=== Yubi Challenge: Adversarial Market-Making Agent ===")
    print(f"Steps Simulated  : {result.steps}")
    print(f"Total Fills      : {result.total_fills} (Toxic: {result.toxic_fills})")
    print(f"Final PnL        : {result.final_pnl:.4f}")
    print(f"Max Drawdown     : {result.max_drawdown:.4f}")
    print(f"Sharpe Ratio     : {result.sharpe_ratio:.4f}")
    print(f"Final Inventory  : {result.final_inventory:.4f}")
    print(f"Circuit Halted   : {result.halted}")
    print(f"Runtime          : {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
