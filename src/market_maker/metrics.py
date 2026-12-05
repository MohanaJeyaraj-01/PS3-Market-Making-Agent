
import math
import statistics
from typing import Sequence

from src.market_maker.models import validate_finite_float


def compute_latency_percentiles(latencies_us: Sequence[float]) -> dict[str, float]:
    """
    Compute p50, p95, p99, and mean latency in microseconds using
    linear interpolation on sorted samples.
    """
    if not latencies_us:
        return {"p50_us": 0.0, "p95_us": 0.0, "p99_us": 0.0, "mean_us": 0.0}

    ordered = sorted(float(x) for x in latencies_us)
    n = len(ordered)

    def _percentile(q: float) -> float:
        if n == 1:
            return ordered[0]
        pos = (n - 1) * q
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return ordered[lo]
        frac = pos - lo
        return ordered[lo] + frac * (ordered[hi] - ordered[lo])

    return {
        "p50_us": _percentile(0.50),
        "p95_us": _percentile(0.95),
        "p99_us": _percentile(0.99),
        "mean_us": sum(ordered) / n,
    }


class PerformanceTracker:
    """
    Tracks trading performance, execution economics, and risk metrics.

    Sharpe ratio assumption:
    - Return series consists of per-step mark-to-market P&L increments
      (equity_t - equity_{t-1}, starting from initial_capital).
    - Because market-making simulations run from zero cash/inventory baseline,
      dollar P&L increments are used rather than percentage capital returns.
    - Per-step Sharpe is reported by default.
    - Annualized Sharpe is only calculated when the caller supplies a justified
      annualization_steps value; simulation steps are not assumed to be years.
    """

    def __init__(
        self,
        initial_capital: float = 0.0,
        annualization_steps: float | None = None,
    ):
        validate_finite_float(initial_capital, "initial_capital", min_value=0.0)
        if annualization_steps is not None:
            validate_finite_float(
                annualization_steps, "annualization_steps", strictly_positive=True
            )
        self.initial_capital = float(initial_capital)
        self.annualization_steps = (
            float(annualization_steps) if annualization_steps is not None else None
        )
        self.equity_history: list[float] = []
        self.max_inventory = 0
        self.peak_equity = float(initial_capital)
        self.max_drawdown = 0.0

    def record(self, execution_engine, market_price: float):
        validate_finite_float(market_price, "market_price", strictly_positive=True)
        equity = self.initial_capital + execution_engine.get_unrealized_pnl(
            market_price
        )

        self.equity_history.append(equity)

        self.max_inventory = max(
            self.max_inventory,
            abs(execution_engine.inventory),
        )

        self.peak_equity = max(self.peak_equity, equity)

        drawdown = self.peak_equity - equity

        self.max_drawdown = max(
            self.max_drawdown,
            drawdown,
        )

    def calculate_step_pnls(self) -> list[float]:
        """Return per-step mark-to-market P&L deltas from initial_capital."""
        if not self.equity_history:
            return []
        prev = self.initial_capital
        deltas: list[float] = []
        for equity in self.equity_history:
            deltas.append(equity - prev)
            prev = equity
        return deltas

    def calculate_sharpe_ratio(self) -> tuple[float, float | None]:
        """Return (per_step_sharpe, annualized_sharpe_or_none)."""
        deltas = self.calculate_step_pnls()
        if len(deltas) < 2:
            return 0.0, (0.0 if self.annualization_steps is not None else None)
        vol = statistics.stdev(deltas)
        if vol <= 0.0 or not math.isfinite(vol):
            return 0.0, (0.0 if self.annualization_steps is not None else None)
        per_step = statistics.mean(deltas) / vol
        annualized = (
            per_step * math.sqrt(self.annualization_steps)
            if self.annualization_steps is not None
            else None
        )
        return per_step, annualized

    def calculate(self, execution_engine):
        submitted = execution_engine.total_submitted_quantity
        filled = sum(
            trade.quantity for trade in execution_engine.trades
        )

        fill_rate = filled / submitted if submitted else 0.0
        net_pnl = (
            self.equity_history[-1] - self.initial_capital
            if self.equity_history
            else 0.0
        )
        total_fees = float(getattr(execution_engine, "total_fees", 0.0))
        gross_pnl = net_pnl + total_fees
        per_step_sharpe, annualized_sharpe = self.calculate_sharpe_ratio()

        return {
            "total_pnl": net_pnl,
            "net_pnl": net_pnl,
            "gross_pnl": gross_pnl,
            "max_drawdown": self.max_drawdown,
            "per_step_sharpe": per_step_sharpe,
            # Backward-compatible alias; explicitly per-step, not annualized.
            "sharpe_ratio": per_step_sharpe,
            "annualized_sharpe_ratio": annualized_sharpe,
            "sharpe_annualization_steps": self.annualization_steps,
            "trade_count": len(execution_engine.trades),
            "filled_quantity": filled,
            "submitted_quantity": submitted,
            "fill_rate": fill_rate,
            "max_inventory": self.max_inventory,
            "final_inventory": execution_engine.inventory,
            "total_fees": total_fees,
            "maker_volume": getattr(execution_engine, "maker_volume", 0),
            "taker_volume": getattr(execution_engine, "taker_volume", 0),
            "suppressed_duplicates": getattr(
                execution_engine, "suppressed_duplicates", 0
            ),
            "rejected_orders": getattr(execution_engine, "rejected_orders", 0),
        }
