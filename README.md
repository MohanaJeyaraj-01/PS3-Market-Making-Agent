# Adversarial Market-Making Agent

A quantitative market-making agent designed to generate bid and ask quotes, manage inventory exposure, control execution risk, and evaluate performance under different synthetic market conditions.

## Features

- **Fair-Value Estimation:** Uses market microprice and order-flow imbalance.
- **Dynamic Spreads:** Adjusts spreads using volatility and market-toxicity signals.
- **Inventory Management:** Skews quote prices and adjusts bid/ask quantities according to inventory.
- **Risk Management:** Enforces order-size and inventory limits.
- **Execution Simulation:** Supports order placement, cancellation, partial fills, and full fills.
- **Performance Evaluation:** Tracks P&L, drawdown, fill rate, trade count, and inventory.
- **Adversarial Benchmarking:** Evaluates performance across normal, volatile-shock, informed-toxic, and adversarial-sweeper market regimes.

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
- GNU Make (for Make commands)
- Docker (optional, for containerized execution)
- No third-party runtime Python packages required.
- Automated tests use Python's standard `unittest` framework.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/MohanaJeyaraj-01/PS3-Market-Making-Agent.git
cd PS3-Market-Making-Agent
```

### Run the Agent

Using Make:

```bash
make run
```

Alternatively, run directly with Python:

```bash
python -m src.market_maker.main
```

### Run Tests

```bash
make test
```

Alternatively:

```bash
python -m unittest discover -s tests -v
```

### Run Multi-Regime Benchmark

```bash
make benchmark
```

Alternatively, run a custom benchmark:

```bash
python benchmark.py --seeds 1,2,3 --steps 500 --output-dir final_benchmark
```

The benchmark evaluates the strategy across multiple market regimes and generates JSON and CSV reports.

### Run Using Docker

Build the Docker image:

```bash
docker build -t yubi-market-maker .
```

Run the container:

```bash
docker run --rm yubi-market-maker
```

## Available Make Commands

| Command | Description |
|---|---|
| `make run` | Run the market-making simulation |
| `make test` | Execute the automated test suite |
| `make benchmark` | Run the multi-regime benchmark |

## Verification

The following checks were successfully completed in the development environment:

- **Automated Tests:** 105 tests passed.
- **Simulation:** `make run` executed successfully.
- **Benchmark:** Completed across 4 market regimes and 10 seeds, with 500 steps per seed.
- **Docker Build:** Image built successfully.
- **Docker Execution:** Container ran successfully and completed the simulation.

## Preliminary Benchmark Results

The following results are from a three-seed experiment comparing the adaptive strategy with a fixed-spread baseline.

| Market Regime | Adaptive Strategy P&L | Fixed-Spread Baseline P&L |
|---|---:|---:|
| Normal | -13.75 | -121.95 |
| Volatile Shock | -89.11 | +123.72 |
| Informed Toxic | -15.81 | -165.91 |
| Adversarial Sweeper | -0.05 | +67.16 |

These results are preliminary and should not be interpreted as conclusive statistical evidence. The adaptive strategy performs better in some regimes but not all. Negative P&L in certain regimes highlights the remaining challenges of adverse selection and volatility.

## Simulation Assumptions and Limitations

- Market data is generated synthetically using seeded random processes.
- Execution is simplified and does not fully model exchange queue priority or realistic order-book depth.
- Results depend on simulator assumptions and are not evidence of live-market profitability.
- The simulator is sequential; concurrent order processing is not implemented.

## License

Developed for the Yubi Engineering Campus Challenge.
