
import unittest

from src.market_maker.execution import ExecutionEngine
from src.market_maker.models import Quote, Side
from src.market_maker.metrics import PerformanceTracker


class TestPerformanceTracker(unittest.TestCase):

    def setUp(self):
        self.engine = ExecutionEngine()
        self.tracker = PerformanceTracker()

    def test_records_profit_and_inventory(self):
        quote = Quote(99.95, 100.05, 10, 10)
        self.engine.place_quotes(quote, timestamp=1)

        self.engine.process_market_order(
            Side.SELL, 4, timestamp=2
        )

        self.tracker.record(self.engine, 100)

        results = self.tracker.calculate(self.engine)

        self.assertAlmostEqual(results["total_pnl"], 0.2)
        self.assertEqual(results["max_inventory"], 4)
        self.assertEqual(results["final_inventory"], 4)

    def test_calculates_fill_rate(self):
        quote = Quote(99.95, 100.05, 10, 10)
        self.engine.place_quotes(quote, timestamp=1)

        self.engine.process_market_order(
            Side.SELL, 4, timestamp=2
        )

        results = self.tracker.calculate(self.engine)

        self.assertEqual(results["filled_quantity"], 4)
        self.assertEqual(results["submitted_quantity"], 20)
        self.assertAlmostEqual(results["fill_rate"], 0.2)

    def test_tracks_maximum_drawdown(self):
        quote = Quote(99.95, 100.05, 10, 10)
        self.engine.place_quotes(quote, timestamp=1)

        self.engine.process_market_order(
            Side.SELL, 4, timestamp=2
        )

        self.tracker.record(self.engine, 100)
        self.tracker.record(self.engine, 90)

        self.assertAlmostEqual(
            self.tracker.max_drawdown, 40.0
        )

    def test_trade_count(self):
        quote = Quote(99.95, 100.05, 10, 10)
        self.engine.place_quotes(quote, timestamp=1)

        self.engine.process_market_order(
            Side.SELL, 4, timestamp=2
        )

        results = self.tracker.calculate(self.engine)

        self.assertEqual(results["trade_count"], 1)

    def test_empty_tracker_returns_zero_metrics(self):
        results = self.tracker.calculate(self.engine)
        self.assertEqual(results["total_pnl"], 0.0)
        self.assertEqual(results["fill_rate"], 0.0)
        self.assertEqual(results["max_drawdown"], 0.0)

    def test_sharpe_is_per_step_by_default_without_annualization(self):
        tracker = PerformanceTracker()
        tracker.equity_history = [1.0, 3.0, 2.0, 5.0]
        per_step, annualized = tracker.calculate_sharpe_ratio()
        self.assertIsNone(annualized)
        results = tracker.calculate(self.engine)
        self.assertAlmostEqual(results["sharpe_ratio"], per_step)
        self.assertIsNone(results["annualized_sharpe_ratio"])
        self.assertIsNone(results["sharpe_annualization_steps"])

    def test_annualized_sharpe_requires_explicit_steps_per_year(self):
        tracker = PerformanceTracker(annualization_steps=252)
        tracker.equity_history = [1.0, 3.0, 2.0, 5.0]
        per_step, annualized = tracker.calculate_sharpe_ratio()
        self.assertAlmostEqual(annualized, per_step * (252 ** 0.5))

    def test_rejects_nan_market_price(self):
        with self.assertRaises(ValueError):
            self.tracker.record(self.engine, float("nan"))

    def test_tracks_fees_and_volume_breakdown(self):
        engine = ExecutionEngine(maker_fee_rate=0.001)
        tracker = PerformanceTracker()
        quote = Quote(99.95, 100.05, 10, 10)
        engine.place_quotes(quote, timestamp=1)
        engine.process_market_order(Side.SELL, 10, timestamp=2)
        tracker.record(engine, 100.0)
        results = tracker.calculate(engine)
        self.assertAlmostEqual(results["total_fees"], 0.9995)
        self.assertEqual(results["maker_volume"], 10)
        self.assertEqual(results["taker_volume"], 0)


if __name__ == "__main__":
    unittest.main()
