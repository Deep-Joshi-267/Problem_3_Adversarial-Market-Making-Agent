# SUBMISSION.md

**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Deep Joshi
**Institution & Roll Identifier:** VIT Bhopal University 
**GitHub Repository Link:** (https://github.com/Deep-Joshi-267/Problem_3_Adversarial-Market-Making-Agent.git) 
**Target Commit Hash:** ddbf1980f62af1864049835559e7f3a906bb13e6  

## 1. Problem Definition
Automated market makers earn the bid-ask spread by continuously quoting two-sided limit orders. However, they face **adverse selection** from informed ("toxic") traders who trade ahead of directional price moves, leaving the market maker with losing inventory. The goal is to maximize risk-adjusted spread capture while remaining resilient against toxic order flow and inventory risk.

## 2. Solution Approach with Use Case
- **Step 1:** Ingest each `MarketTick` (mid-price, volatility, last trade side/size).
- **Step 2:** Compute a bounded toxicity score in `[0, 1]` using rolling VPIN-style volume imbalance, signed-flow EWMA, and adverse price-impact correlation.
- **Step 3:** Compute the Avellaneda-Stoikov reservation price to skew quotes away from excess inventory.
- **Step 4:** Widen half-spreads and throttle order sizes proportionally to the toxicity score.
- **Step 5:** Enforce hard inventory caps and a drawdown circuit breaker that halts quoting if losses exceed `max_drawdown`.
- **Trade-off:** Widening spreads during toxic bursts reduces fill rate in calm-to-toxic transitions but sharply cuts adverse-selection losses.

## 3. User Interface Design
Not applicable (headless algorithmic trading engine with structured CLI benchmark output).

## 4. System Architecture & Technical Approach
- **Mathematical Formulation:**
  - Reservation price: $r = s - q \gamma \sigma^2 \tau$
  - Optimal half-spread: $\delta = \frac{1}{2}\gamma\sigma^2\tau + \frac{1}{\gamma}\ln(1 + \frac{\gamma}{\kappa})$
  - Toxicity-adjusted half-spread: $\delta_{\text{adj}} = \delta \cdot (1 + (M - 1) \cdot \text{toxicity})$
- **Data Structures:** Fixed-length `collections.deque` for $O(1)$ rolling VPIN windows and immutable `@dataclass(frozen=True)` value objects for ticks, quotes, and fills.

## 5. Invariants, Concurrency & Edge Conditions
- **No Crossed Quotes:** `bid_price < ask_price` and strictly positive, finite prices enforced at construction.
- **Hard Inventory Bounds:** Offending quote side size is forced to `0.0` at `±max_inventory`.
- **Drawdown Circuit Breaker:** Quoting halts (`None`) if `peak_equity - equity >= max_drawdown`.
- **Edge Cases Tested:** Near-zero mid-prices, extreme inventory, sustained one-sided toxic flow, and invalid tick inputs.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on `AdversarialMarketSimulator` (2,000 steps, `initial_mid=100.0`, `base_vol=0.15`, `toxic_burst_prob=0.10`, `seed=42`). Exact metrics are printed by `python -m src.main` in under 100 ms.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-off:** Pure Python `deque` + dataclasses prioritize readability and zero external runtime dependencies over C-level SIMD speed.
- **10× Scale Bottleneck:** Per-tick Python object allocation and `sum()` over the rolling window. Remediation: pre-allocated NumPy ring buffers or Cython/Rust extension for sub-microsecond tick-to-quote latency.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI coding assistant.
- **Flawed Logic Caught:** Initial spread rounding could collapse `bid_price == ask_price` when `mid_price` approached `tick_size`; fixed by clamping `raw_ask >= raw_bid + tick_size` and adding an explicit post-rounding guard tested in `test_quote_never_crossed_or_non_positive`.
