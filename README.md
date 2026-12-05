# Adversarial Market-Making Agent

A quantitative market-making agent designed to generate bid and ask quotes, manage inventory exposure, control execution risk, and evaluate performance under different synthetic market conditions.

## Features

- **Fair-value estimation:** Uses market microprice and order-flow imbalance.
- **Dynamic spreads:** Adjusts spreads using volatility and market-toxicity signals.
- **Inventory management:** Skews quote prices and adjusts bid/ask quantities according to inventory.
- **Risk management:** Enforces order-size and inventory limits.
- **Execution simulation:** Supports order placement, cancellation, partial fills, and full fills.
- **Performance evaluation:** Tracks P&L, drawdown, fill rate, trade count, and inventory.
- **Adversarial benchmarking:** Evaluates performance across normal, volatile-shock, informed-toxic, and adversarial-sweeper regimes.

## Architecture

```text
Market Simulator
       |
       v
Market State
       |
       v
Market-Making Strategy
       |
       v
Risk Manager
       |
       v
Execution Engine
       |
       v
Performance Tracker
       |
       v
Benchmark and Metrics
```

## Project Structure

```text
PS3-Market-Making-Agent/
├── src/
│   └── market_maker/
│       ├── models.py
│       ├── simulator.py
│       ├── strategy.py
│       ├── risk.py
│       ├── execution.py
│       ├── metrics.py
│       └── main.py
├── tests/
├── benchmark.py
├── profiling_utils.py
├── Dockerfile
├── Makefile
├── requirements.txt
├── SUBMISSION.md
└── README.md
```

## Requirements

- Python 3.13.12
- No third-party runtime Python packages required.
- The automated test suite uses Python's standard `unittest` framework.

## Run the Agent

```powershell
python -m src.market_maker.main
```

## Run Tests

```powershell
python -m unittest discover -s tests -v
```

## Run Multi-Regime Benchmark

```powershell
python benchmark.py --seeds 1,2,3 --steps 500 --output-dir final_benchmark
```

The benchmark generates JSON and CSV reports for strategy evaluation.

## Latest Verification

- Automated tests: **105 passed**
- Benchmark: 4 market regimes, 3 seeds, 500 steps per seed, and 2 strategies.
- Benchmark execution time: **1.511 seconds** in the recorded local run.

### Preliminary Benchmark Results

| Market regime | Adaptive strategy P&L | Fixed-spread baseline P&L |
|---|---:|---:|
| Normal | -13.75 | -121.95 |
| Volatile shock | -89.11 | +123.72 |
| Informed toxic | -15.81 | -165.91 |
| Adversarial sweeper | -0.05 | +67.16 |

These are preliminary results from a three-seed experiment, not conclusive statistical evidence. The adaptive strategy performs better in some regimes but not all. Negative P&L in certain regimes highlights the remaining challenges of adverse selection and volatility.

## Simulation Assumptions and Limitations

- Market data is generated synthetically using seeded random processes.
- Execution is simplified and does not fully model exchange queue priority or realistic order-book depth.
- Results depend on simulator assumptions and are not evidence of live-market profitability.
- The simulator is sequential; concurrent order processing is not implemented.

## License

Developed for the Yubi Engineering Campus Challenge.