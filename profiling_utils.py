
import time
from src.market_maker.main import run_simulation

steps = 5000

start = time.perf_counter()
result = run_simulation(steps=steps, seed=42)
elapsed = time.perf_counter() - start

print(f"Simulation steps: {steps}")
print(f"Elapsed time: {elapsed:.4f} seconds")
print(f"Steps per second: {steps / elapsed:.0f}")
print(f"Total P&L: {result['total_pnl']:.2f}")
print(f"Maximum drawdown: {result['max_drawdown']:.2f}")
