import csv
import io
import json
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from src.market_maker.execution import ExecutionEngine
from src.market_maker.metrics import PerformanceTracker, compute_latency_percentiles
from src.market_maker.models import (
    MarketRegime,
    MarketState,
    Quote,
    Trade,
    validate_finite_float,
    validate_int,
)
from src.market_maker.risk import RiskManager
from src.market_maker.simulator import MarketSimulator
from src.market_maker.strategy import MarketMakingStrategy


DEFAULT_REGIMES: tuple[str, ...] = tuple(r.value for r in MarketRegime)


class FixedSpreadBaselineStrategy:
    """
    Simple fixed-spread baseline market-making strategy.

    Quotes symmetrically around mid-price with a static half-spread and fixed
    order size, without volatility, toxicity, markout, or inventory adaptation.
    """

    def __init__(
        self,
        half_spread: float = 0.04,
        base_quantity: int = 10,
        max_inventory: int = 100,
        tick_size: float = 0.01,
    ):
        validate_finite_float(half_spread, "half_spread", strictly_positive=True)
        validate_int(base_quantity, "base_quantity", min_value=1)
        validate_int(max_inventory, "max_inventory", min_value=1)
        validate_finite_float(tick_size, "tick_size", strictly_positive=True)

        self.half_spread = float(half_spread)
        self.base_quantity = base_quantity
        self.max_inventory = max_inventory
        self.tick_size = float(tick_size)

    def record_trades(self, trades: Sequence[Trade]) -> None:
        """No-op for compatibility with the adaptive evaluation loop."""
        return None

    def generate_quote(self, market: MarketState, inventory: int = 0) -> Quote:
        if not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")
        validate_int(inventory, "Inventory")

        bid_price = max(
            self.tick_size,
            round(
                round((market.mid_price - self.half_spread) / self.tick_size)
                * self.tick_size,
                8,
            ),
        )
        ask_price = max(
            bid_price + self.tick_size,
            round(
                round((market.mid_price + self.half_spread) / self.tick_size)
                * self.tick_size,
                8,
            ),
        )
        return Quote(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_quantity=self.base_quantity,
            ask_quantity=self.base_quantity,
        )


def _default_strategy_factories(
    max_inventory: int, tick_size: float
) -> Dict[str, Callable[[], object]]:
    return {
        "adaptive": lambda: MarketMakingStrategy(
            max_inventory=max_inventory, tick_size=tick_size
        ),
        "fixed_spread_baseline": lambda: FixedSpreadBaselineStrategy(
            half_spread=0.04,
            base_quantity=10,
            max_inventory=max_inventory,
            tick_size=tick_size,
        ),
    }


def run_strategy_episode(
    strategy_name: str,
    strategy_factory: Callable[[], object],
    regime: str,
    seed: int,
    steps: int = 500,
    maker_fee_rate: float = 0.0002,
    taker_fee_rate: float = 0.0005,
    skip_unchanged: bool = True,
    max_inventory: int = 100,
    max_order_size: int = 10,
    max_drawdown: Optional[float] = 100.0,
    cooldown_steps: int = 20,
    annualization_steps: Optional[float] = None,
) -> tuple[dict, List[float]]:
    """
    Execute one reproducible (regime, seed, strategy) episode and return
    (episode_metrics, per_step_agent_execution_latencies_us).
    """
    validate_int(steps, "steps", min_value=1)
    validate_int(seed, "seed")
    validate_int(max_inventory, "max_inventory", min_value=1)
    validate_int(max_order_size, "max_order_size", min_value=1)
    validate_int(cooldown_steps, "cooldown_steps", min_value=0)
    validate_finite_float(
        maker_fee_rate, "maker_fee_rate", min_value=-0.05, max_value=0.1
    )
    validate_finite_float(
        taker_fee_rate, "taker_fee_rate", min_value=0.0, max_value=0.1
    )
    if annualization_steps is not None:
        validate_finite_float(
            annualization_steps, "annualization_steps", strictly_positive=True
        )
    if max_drawdown is not None:
        validate_finite_float(
            max_drawdown, "max_drawdown", strictly_positive=True
        )

    simulator = MarketSimulator(seed=seed, regime=regime)
    strategy = strategy_factory()
    risk_manager = RiskManager(
        max_inventory=max_inventory,
        max_order_size=max_order_size,
        max_drawdown=max_drawdown,
        cooldown_steps=cooldown_steps,
    )
    execution = ExecutionEngine(
        risk_manager=risk_manager,
        maker_fee_rate=maker_fee_rate,
        taker_fee_rate=taker_fee_rate,
        tick_size=simulator.tick_size,
    )
    tracker = PerformanceTracker(annualization_steps=annualization_steps)

    recorded_trade_count = 0
    step_latencies_us: List[float] = []

    for _ in range(steps):
        market = simulator.step()
        incoming_side, incoming_quantity = simulator.next_market_order()

        t0_ns = time.perf_counter_ns()
        quote = strategy.generate_quote(market, inventory=execution.inventory)
        execution.place_quotes(
            quote,
            market.timestamp,
            market=market,
            skip_unchanged=skip_unchanged,
        )
        execution.process_market_order(
            incoming_side,
            incoming_quantity,
            market.timestamp,
            market=market,
        )
        if len(execution.trades) > recorded_trade_count:
            strategy.record_trades(execution.trades[recorded_trade_count:])
            recorded_trade_count = len(execution.trades)

        tracker.record(execution, market.mid_price)
        current_drawdown = max(
            0.0, tracker.peak_equity - tracker.equity_history[-1]
        )
        risk_manager.update_drawdown(
            current_drawdown, inventory=execution.inventory
        )
        t1_ns = time.perf_counter_ns()

        step_latencies_us.append((t1_ns - t0_ns) / 1000.0)

    metrics = tracker.calculate(execution)
    latency_stats = compute_latency_percentiles(step_latencies_us)

    episode = {
        "regime": regime,
        "strategy": strategy_name,
        "seed": seed,
        "steps": steps,
        "gross_pnl": metrics["gross_pnl"],
        "total_fees": metrics["total_fees"],
        "net_pnl": metrics["net_pnl"],
        "max_drawdown": metrics["max_drawdown"],
        "sharpe_ratio": metrics["sharpe_ratio"],
        "per_step_sharpe": metrics["per_step_sharpe"],
        "fill_rate": metrics["fill_rate"],
        "maker_volume": metrics["maker_volume"],
        "taker_volume": metrics["taker_volume"],
        "filled_quantity": metrics["filled_quantity"],
        "submitted_quantity": metrics["submitted_quantity"],
        "max_inventory": metrics["max_inventory"],
        "final_inventory": metrics["final_inventory"],
        "trade_count": metrics["trade_count"],
        "circuit_breaker_trips": risk_manager.circuit_breaker_trips,
        "latency_p50_us": latency_stats["p50_us"],
        "latency_p95_us": latency_stats["p95_us"],
        "latency_p99_us": latency_stats["p99_us"],
    }
    return episode, step_latencies_us


def run_benchmark_suite(
    regimes: Sequence[str] = DEFAULT_REGIMES,
    seeds: Optional[Sequence[int]] = None,
    steps: int = 500,
    maker_fee_rate: float = 0.0002,
    taker_fee_rate: float = 0.0005,
    skip_unchanged: bool = True,
    max_inventory: int = 100,
    max_order_size: int = 10,
    max_drawdown: Optional[float] = 100.0,
    cooldown_steps: int = 20,
    annualization_steps: Optional[float] = None,
    strategy_factories: Optional[Dict[str, Callable[[], object]]] = None,
) -> dict:
    """
    Run multi-seed, multi-regime benchmarks comparing adaptive and baseline
    strategies under identical market sequences and execution economics.
    """
    validate_int(steps, "steps", min_value=1)
    if not regimes:
        raise ValueError("regimes cannot be empty")
    seed_list = list(seeds) if seeds is not None else list(range(1, 11))
    if not seed_list:
        raise ValueError("seeds cannot be empty")
    for s in seed_list:
        validate_int(s, "seed")

    factories = strategy_factories or _default_strategy_factories(
        max_inventory=max_inventory, tick_size=0.01
    )
    if not factories:
        raise ValueError("strategy_factories cannot be empty")

    bench_start = time.perf_counter()
    episodes: List[dict] = []
    summary: List[dict] = []

    for regime in regimes:
        # Validate regime early via MarketSimulator normalization
        MarketRegime(regime)
        for strategy_name, factory in factories.items():
            group_episodes: List[dict] = []
            pooled_latencies_us: List[float] = []

            for seed in seed_list:
                ep, lat_us = run_strategy_episode(
                    strategy_name=strategy_name,
                    strategy_factory=factory,
                    regime=regime,
                    seed=seed,
                    steps=steps,
                    maker_fee_rate=maker_fee_rate,
                    taker_fee_rate=taker_fee_rate,
                    skip_unchanged=skip_unchanged,
                    max_inventory=max_inventory,
                    max_order_size=max_order_size,
                    max_drawdown=max_drawdown,
                    cooldown_steps=cooldown_steps,
                    annualization_steps=annualization_steps,
                )
                episodes.append(ep)
                group_episodes.append(ep)
                pooled_latencies_us.extend(lat_us)

            n = len(group_episodes)
            lat_stats = compute_latency_percentiles(pooled_latencies_us)
            summary.append(
                {
                    "regime": regime,
                    "strategy": strategy_name,
                    "seed_count": n,
                    "steps_per_seed": steps,
                    "mean_gross_pnl": sum(e["gross_pnl"] for e in group_episodes) / n,
                    "mean_total_fees": sum(e["total_fees"] for e in group_episodes) / n,
                    "mean_net_pnl": sum(e["net_pnl"] for e in group_episodes) / n,
                    "mean_max_drawdown": sum(
                        e["max_drawdown"] for e in group_episodes
                    )
                    / n,
                    "worst_max_drawdown": max(
                        e["max_drawdown"] for e in group_episodes
                    ),
                    # Sharpe is per-step unless a time basis is explicitly supplied.
                    "mean_sharpe_ratio": sum(
                        e["per_step_sharpe"] for e in group_episodes
                    )
                    / n,
                    "mean_per_step_sharpe": sum(
                        e["per_step_sharpe"] for e in group_episodes
                    )
                    / n,
                    "mean_fill_rate": sum(e["fill_rate"] for e in group_episodes) / n,
                    "total_maker_volume": sum(
                        e["maker_volume"] for e in group_episodes
                    ),
                    "total_taker_volume": sum(
                        e["taker_volume"] for e in group_episodes
                    ),
                    "mean_maker_volume": sum(
                        e["maker_volume"] for e in group_episodes
                    )
                    / n,
                    "mean_taker_volume": sum(
                        e["taker_volume"] for e in group_episodes
                    )
                    / n,
                    "max_abs_inventory": max(
                        e["max_inventory"] for e in group_episodes
                    ),
                    "mean_max_inventory": sum(
                        e["max_inventory"] for e in group_episodes
                    )
                    / n,
                    "mean_trade_count": sum(
                        e["trade_count"] for e in group_episodes
                    )
                    / n,
                    "total_circuit_breaker_trips": sum(
                        e["circuit_breaker_trips"] for e in group_episodes
                    ),
                    "step_latency_p50_us": lat_stats["p50_us"],
                    "step_latency_p95_us": lat_stats["p95_us"],
                    "step_latency_p99_us": lat_stats["p99_us"],
                }
            )

    total_runtime_seconds = time.perf_counter() - bench_start

    return {
        "metadata": {
            "regimes": list(regimes),
            "seeds": seed_list,
            "steps_per_seed": steps,
            "maker_fee_rate": maker_fee_rate,
            "taker_fee_rate": taker_fee_rate,
            "max_inventory": max_inventory,
            "max_order_size": max_order_size,
            "max_drawdown": max_drawdown,
            "cooldown_steps": cooldown_steps,
            "sharpe_return_basis": "per_step_mtm_pnl_delta",
            "sharpe_annualization_steps": annualization_steps,
            "sharpe_interpretation": (
                "annualized using explicitly supplied steps per year"
                if annualization_steps is not None
                else "per-step Sharpe only; no annualization assumed"
            ),
            "latency_scope": "strategy_quote + execution_matching + markout_record + risk_update (excludes simulator step)",
            "benchmark_runtime_seconds": total_runtime_seconds,
        },
        "summary": summary,
        "episodes": episodes,
    }


def report_to_json(report: dict) -> str:
    """Serialize benchmark report cleanly to formatted JSON."""
    return json.dumps(report, indent=2, sort_keys=False)


def report_to_csv(report: dict, section: str = "summary") -> str:
    """Serialize summary or episode records to CSV."""
    rows = report.get(section, [])
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def format_terminal_summary(report: dict) -> str:
    """Format a concise human-readable terminal table from a benchmark report."""
    meta = report["metadata"]
    lines = [
        "ADVERSARIAL MARKET-MAKING AGENT: MULTI-REGIME BENCHMARK",
        (
            f"Config: seeds={len(meta['seeds'])} ({meta['seeds'][0]}..{meta['seeds'][-1]}), "
            f"steps/seed={meta['steps_per_seed']}, "
            f"maker_fee={meta['maker_fee_rate']:.4%}, taker_fee={meta['taker_fee_rate']:.4%}"
        ),
        (
            f"Sharpe: per-step ({meta['sharpe_return_basis']}) | "
            f"Annualization: {meta['sharpe_annualization_steps']}"
        ),
        "-" * 134,
        (
            f"{'REGIME':<20}"
            f"{'STRATEGY':<22}"
            f"{'GROSS':>9}"
            f"{'FEES':>8}"
            f"{'NET':>9}"
            f"{'MAX DD':>9}"
            f"{'STEP-SR':>8}"
            f"{'FILL%':>8}"
            f"{'MKR/TKR':>12}"
            f"{'MAXINV':>7}"
            f"{'TRADES':>7}"
            f"{'p50/p95/p99(us)':>19}"
        ),
        "-" * 134,
    ]

    for row in report["summary"]:
        mkr_tkr = f"{int(row['mean_maker_volume'])}/{int(row['mean_taker_volume'])}"
        lat = (
            f"{row['step_latency_p50_us']:.1f}/"
            f"{row['step_latency_p95_us']:.1f}/"
            f"{row['step_latency_p99_us']:.1f}"
        )
        lines.append(
            f"{row['regime']:<20}"
            f"{row['strategy']:<22}"
            f"{row['mean_gross_pnl']:>9.2f}"
            f"{row['mean_total_fees']:>8.2f}"
            f"{row['mean_net_pnl']:>9.2f}"
            f"{row['mean_max_drawdown']:>9.2f}"
            f"{row['mean_sharpe_ratio']:>8.2f}"
            f"{row['mean_fill_rate']:>7.2%}"
            f"{mkr_tkr:>12}"
            f"{row['max_abs_inventory']:>7}"
            f"{row['mean_trade_count']:>7.1f}"
            f"{lat:>19}"
        )

    lines.append("-" * 134)
    lines.append(
        f"Total benchmark wall-clock runtime: {meta['benchmark_runtime_seconds']:.3f}s "
        f"(step latencies measure strategy+execution+risk only)."
    )
    return "\n".join(lines)
