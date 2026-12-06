# Yubi Engineering Campus Challenge — PS3
## Adversarial Market-Making Agent

### 1. Problem Definition

The objective is to build an automated market-making agent that continuously provides bid and ask quotes while controlling inventory exposure and execution risk. The system aims to capture spread opportunities and remain resilient across changing market conditions, including adverse selection and toxic order flow.

### 2. Solution Approach and Use Case

We implemented a quantitative, rule-based market-making strategy without machine learning.

The agent:
- Estimates fair value using market microprice and order-flow imbalance.
- Adjusts spreads according to volatility and order-flow toxicity.
- Skews quotes based on current inventory.
- Reduces the quantity on the inventory-increasing side.
- Applies risk limits before order placement.
- Tracks execution and portfolio performance.

### 3. User Interface

The project provides a command-line interface for running the simulation, executing automated tests, and generating multi-regime benchmark reports. A graphical user interface is not implemented because the primary focus is the trading engine and its quantitative evaluation.

### 4. System Architecture and Technical Approach

The system contains six main components:

1. **Market Simulator:** Generates reproducible synthetic market states using seeded random processes.
2. **Market Models:** Defines data structures for market states, quotes, orders, and trades.
3. **Strategy:** Calculates fair value, spreads, inventory skew, and quote quantities.
4. **Risk Manager:** Enforces order-size and inventory constraints.
5. **Execution Engine:** Handles order placement, cancellation, partial fills, and completed trades.
6. **Performance Tracker:** Measures P&L, drawdown, fill rate, trade count, and inventory.

The microprice is calculated as:

\[
P_{\text{micro}} =
\frac{P_{\text{ask}}Q_{\text{bid}}+
P_{\text{bid}}Q_{\text{ask}}}
{Q_{\text{bid}}+Q_{\text{ask}}}
\]

Fair value incorporates order-flow imbalance:

\[
FV=P_{\text{micro}}+
OFI \times TickSize \times SignalMultiplier
\]

The half-spread incorporates volatility and order-flow toxicity:

\[
H=H_0+M\sigma K_v+|OFI|TickSizeK_t
\]

Inventory skew shifts quote prices to discourage further accumulation. Quote quantities are adjusted asymmetrically to encourage inventory reduction.

### 5. Invariants, Concurrency, and Edge Conditions

- Bid price must remain below ask price.
- Prices and quantities must be valid and positive.
- Order quantities are capped by configured limits.
- Projected inventory must remain within the maximum absolute inventory.
- Pending orders are considered when calculating available risk capacity.
- Partial fills update remaining quantity, cash, and inventory.
- Filled and cancelled orders are removed from active orders.
- Risk-off execution cancels stale risk-increasing orders and prevents unwind orders from reversing inventory.

The simulator and execution engine operate sequentially. Concurrent order processing is not implemented.

### 6. Empirical Benchmarks and Performance

The latest recorded local benchmark used Python 3.13.12 and the standard-library runtime, with four synthetic market regimes, three random seeds, 500 steps per seed, and two strategies.

| Regime | Adaptive P&L | Fixed-spread baseline P&L |
|---|---:|---:|
| Normal | -13.75 | -121.95 |
| Volatile shock | -89.11 | +123.72 |
| Informed toxic | -15.81 | -165.91 |
| Adversarial sweeper | -0.05 | +67.16 |

The benchmark completed in 1.511 seconds. The automated test suite passed **105/105 tests**.

These three-seed results are preliminary. They show that the adaptive strategy performs better in normal and informed-toxic conditions in this run, but worse in volatile-shock and adversarial-sweeper conditions. They do not establish consistent profitability or live-market performance.

### 7. Trade-offs and Scalability

The implementation uses lightweight Python data structures and standard-library modules. Its sequential architecture keeps execution simple and reproducible. A 10x workload is expected to be manageable through independent-seed parallelism and optimized simulation, but this scale has not been empirically benchmarked.

The strategy prioritizes inventory control and risk management over maximizing fill rate. This can reduce exposure but may also reduce execution opportunities.

### 8. AI Assistance Audit Log

AI assistance was used for implementation guidance, test design, debugging, profiling, and documentation.

One suggested experiment increased the inventory-skew coefficient from 0.01 to 0.02. Testing across 10 seeds showed that average P&L decreased from 821.49 to 779.00, while average drawdown increased from 216.11 to 223.92. The suggested change was rejected and the original coefficient restored.

AI-assisted changes were evaluated through automated tests, benchmark comparisons, and profiling. A performance optimization replaced `statistics.pstdev()` with a mathematically equivalent population-standard-deviation calculation. The resulting benchmark runtime improved while the recorded trading metrics remained unchanged.

---

**Submission Details**

- Candidate Name: Mohana A
- Registration/Roll Number: 2023503042
- Public GitHub Repository: https://github.com/MohanaJeyaraj-01/PS3-Market-Making-Agent
- Frozen Commit SHA: ff93fd666223763137101cfd6df414bea513ab7d
- Frozen Tag: v1.0-frozen
