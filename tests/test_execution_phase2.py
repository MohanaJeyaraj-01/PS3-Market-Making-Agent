from concurrent.futures import ThreadPoolExecutor
import unittest

from src.market_maker.execution import ExecutionEngine
from src.market_maker.main import run_simulation
from src.market_maker.models import MarketState, OrderStatus, Quote, Side
from src.market_maker.risk import RiskManager


class TestExecutionPhase1And2(unittest.TestCase):

    def setUp(self):
        self.market = MarketState(
            timestamp=1,
            best_bid=99.95,
            best_ask=100.05,
            last_trade_price=100.0,
            bid_size=10,
            ask_size=10,
        )

    def test_price_time_priority_matching(self):
        engine = ExecutionEngine(risk_manager=RiskManager(max_inventory=100, max_order_size=10))
        o_low = engine.submit_order(Side.BUY, 99.90, 5, timestamp=1)
        o_high_first = engine.submit_order(Side.BUY, 99.95, 5, timestamp=1)
        o_high_second = engine.submit_order(Side.BUY, 99.95, 5, timestamp=2)

        trades = engine.process_market_order(Side.SELL, 8, timestamp=3)
        self.assertEqual(len(trades), 2)
        self.assertEqual(trades[0].order_id, o_high_first.order_id)
        self.assertEqual(trades[0].quantity, 5)
        self.assertEqual(trades[1].order_id, o_high_second.order_id)
        self.assertEqual(trades[1].quantity, 3)
        self.assertEqual(o_low.filled_quantity, 0)

    def test_inside_spread_quote_fills_before_touch_depth(self):
        engine = ExecutionEngine()
        quote = Quote(bid_price=99.96, ask_price=100.04, bid_quantity=5, ask_quantity=5)
        engine.place_quotes(quote, timestamp=1, market=self.market)

        trades = engine.process_market_order(Side.SELL, 4, timestamp=1, market=self.market)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].price, 99.96)
        self.assertEqual(trades[0].quantity, 4)

    def test_at_touch_quote_waits_behind_external_queue(self):
        engine = ExecutionEngine(queue_ahead_fraction=1.0)
        quote = Quote(bid_price=99.95, ask_price=100.05, bid_quantity=5, ask_quantity=5)
        engine.place_quotes(quote, timestamp=1, market=self.market)

        # First 6 shares hit external depth (10 ahead -> 4 remaining ahead)
        trades1 = engine.process_market_order(Side.SELL, 6, timestamp=1, market=self.market)
        self.assertEqual(trades1, [])

        # Next 7 shares clear remaining 4 external shares and fill 3 of our order
        trades2 = engine.process_market_order(Side.SELL, 7, timestamp=2, market=self.market)
        self.assertEqual(len(trades2), 1)
        self.assertEqual(trades2[0].quantity, 3)
        self.assertEqual(engine.inventory, 3)

    def test_behind_touch_quote_blocked_by_market_depth(self):
        engine = ExecutionEngine(depth_per_tick=20)
        far_quote = Quote(bid_price=99.55, ask_price=100.45, bid_quantity=10, ask_quantity=10)
        engine.place_quotes(far_quote, timestamp=1, market=self.market)

        trades = engine.process_market_order(Side.SELL, 10, timestamp=1, market=self.market)
        self.assertEqual(trades, [])
        self.assertEqual(engine.inventory, 0)

    def test_crossing_quote_executes_as_taker_with_fees(self):
        engine = ExecutionEngine(maker_fee_rate=0.0002, taker_fee_rate=0.0005)
        crossing_quote = Quote(
            bid_price=100.06,
            ask_price=100.20,
            bid_quantity=10,
            ask_quantity=10,
        )
        trades = engine.place_quotes(crossing_quote, timestamp=1, market=self.market)
        self.assertEqual(len(trades), 1)
        self.assertFalse(trades[0].is_maker)
        self.assertEqual(trades[0].price, 100.05)
        self.assertEqual(trades[0].quantity, 10)
        self.assertEqual(engine.taker_volume, 10)
        expected_fee = 100.05 * 10 * 0.0005
        self.assertAlmostEqual(engine.total_fees, expected_fee)
        self.assertAlmostEqual(engine.cash, -(100.05 * 10 + expected_fee))

    def test_idempotency_and_duplicate_suppression(self):
        engine = ExecutionEngine()
        quote = Quote(99.95, 100.05, 10, 10)

        engine.place_quotes(quote, timestamp=1, idempotency_key="q-1")
        engine.place_quotes(quote, timestamp=1, idempotency_key="q-1")
        self.assertEqual(engine.total_submitted_quantity, 20)
        self.assertEqual(engine.suppressed_duplicates, 1)

        o1 = engine.submit_order(Side.BUY, 99.94, 2, timestamp=2, client_order_id="cid-1")
        o2 = engine.submit_order(Side.BUY, 99.94, 2, timestamp=2, client_order_id="cid-1")
        self.assertIsNotNone(o1)
        self.assertIsNone(o2)
        self.assertEqual(engine.suppressed_duplicates, 2)

        t1 = engine.process_market_order(Side.SELL, 2, timestamp=3, event_id="evt-1")
        t2 = engine.process_market_order(Side.SELL, 2, timestamp=3, event_id="evt-1")
        self.assertEqual(len(t1), 1)
        self.assertEqual(len(t2), 0)
        self.assertEqual(engine.suppressed_duplicates, 3)

    def test_skip_unchanged_preserves_orders(self):
        engine = ExecutionEngine()
        quote = Quote(99.95, 100.05, 10, 10)
        engine.place_quotes(quote, timestamp=1, market=self.market, skip_unchanged=True)
        first_ids = set(engine.active_orders.keys())

        engine.place_quotes(quote, timestamp=2, market=self.market, skip_unchanged=True)
        second_ids = set(engine.active_orders.keys())
        self.assertEqual(first_ids, second_ids)
        self.assertEqual(engine.total_submitted_quantity, 20)

    def test_submit_order_respects_pending_and_price_collar(self):
        risk = RiskManager(max_inventory=10, max_order_size=10, max_price_deviation_pct=0.05)
        engine = ExecutionEngine(risk_manager=risk)

        # Rejects out-of-collar price
        bad = engine.submit_order(Side.BUY, 150.0, 5, timestamp=1, market=self.market)
        self.assertEqual(bad.status, OrderStatus.REJECTED)
        self.assertEqual(engine.rejected_orders, 1)

        # Pending accounting across separate submit_order calls
        o1 = engine.submit_order(Side.BUY, 99.95, 7, timestamp=1, market=self.market)
        o2 = engine.submit_order(Side.BUY, 99.94, 6, timestamp=1, market=self.market)
        o3 = engine.submit_order(Side.BUY, 99.93, 2, timestamp=1, market=self.market)
        self.assertEqual(o1.quantity, 7)
        self.assertEqual(o2.quantity, 3)
        self.assertEqual(o3.status, OrderStatus.REJECTED)

    def test_rejects_invalid_timestamps_and_nan_pnl(self):
        engine = ExecutionEngine()
        quote = Quote(99.95, 100.05, 10, 10)
        engine.place_quotes(quote, timestamp=5)

        with self.assertRaises(ValueError):
            engine.place_quotes(quote, timestamp=4)
        with self.assertRaises(ValueError):
            engine.process_market_order(Side.BUY, 1, timestamp=float("inf"))
        with self.assertRaises(ValueError):
            engine.get_unrealized_pnl(float("nan"))

    def test_decimal_cash_precision_over_many_fills(self):
        engine = ExecutionEngine(maker_fee_rate=0.0001)
        for i in range(1, 201):
            engine.place_quotes(Quote(99.95, 100.05, 1, 1), timestamp=i)
            engine.process_market_order(Side.SELL, 1, timestamp=i)
            engine.process_market_order(Side.BUY, 1, timestamp=i)

        expected_gross = 200 * (100.05 - 99.95)
        expected_fees = 200 * (99.95 + 100.05) * 0.0001
        self.assertEqual(engine.inventory, 0)
        self.assertAlmostEqual(engine.cash, expected_gross - expected_fees, places=8)

    def test_concurrent_execution_preserves_invariants(self):
        risk = RiskManager(max_inventory=20, max_order_size=5)
        engine = ExecutionEngine(risk_manager=risk, maker_fee_rate=0.0002)
        quote = Quote(99.95, 100.05, 5, 5)

        def worker(idx: int):
            for step in range(50):
                if idx % 2 == 0:
                    engine.place_quotes(quote, timestamp=1)
                else:
                    side = Side.BUY if step % 2 == 0 else Side.SELL
                    engine.process_market_order(side, 3, timestamp=1)
                snap = engine.get_snapshot()
                self.assertLessEqual(abs(snap["inventory"]), 20)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, i) for i in range(4)]
            for f in futures:
                f.result()

        self.assertLessEqual(abs(engine.inventory), 20)

    def test_run_simulation_integration(self):
        results = run_simulation(steps=100, seed=42)
        self.assertIn("total_pnl", results)
        self.assertIn("total_fees", results)
        self.assertIn("maker_volume", results)
        self.assertIn("circuit_breaker_trips", results)
        self.assertIn("risk_off", results)
        self.assertLessEqual(results["max_inventory"], 100)

    def test_run_simulation_unified_inventory_and_non_duplicate_markout_feedback(self):
        from unittest.mock import patch
        from src.market_maker.strategy import MarketMakingStrategy

        recorded_batches = []
        orig_record_trades = MarketMakingStrategy.record_trades

        def spy_record_trades(self_strat, trades):
            recorded_batches.append(list(trades))
            return orig_record_trades(self_strat, trades)

        with patch.object(
            MarketMakingStrategy, "record_trades", autospec=True, side_effect=spy_record_trades
        ):
            results = run_simulation(
                steps=120,
                seed=42,
                max_inventory=15,
                max_drawdown=200.0,
            )

        self.assertEqual(results["max_inventory_limit"], 15)
        self.assertLessEqual(results["max_inventory"], 15)
        all_recorded = [t for batch in recorded_batches for t in batch]
        self.assertEqual(len(all_recorded), results["trade_count"])
        self.assertEqual(
            len({(t.order_id, t.timestamp, t.quantity, t.price) for t in all_recorded}),
            len(all_recorded),
        )

    def test_risk_off_caps_preexisting_unwind_order_to_inventory(self):
        risk = RiskManager(max_inventory=20, max_order_size=10, max_drawdown=5.0)
        engine = ExecutionEngine(risk_manager=risk)
        engine.inventory = 5
        engine.submit_order(Side.SELL, 100.05, 10, timestamp=1, market=self.market)

        risk.update_drawdown(6.0, inventory=engine.inventory)
        trades = engine.process_market_order(
            Side.BUY, 100, timestamp=2, market=self.market
        )

        self.assertEqual(sum(t.quantity for t in trades), 5)
        self.assertEqual(engine.inventory, 0)
        self.assertEqual(engine.active_orders, {})

    def test_risk_off_cancels_stale_orders_when_flat(self):
        risk = RiskManager(max_inventory=20, max_order_size=10, max_drawdown=5.0)
        engine = ExecutionEngine(risk_manager=risk)
        engine.place_quotes(Quote(99.95, 100.05, 5, 5), timestamp=1, market=self.market)

        risk.update_drawdown(6.0, inventory=engine.inventory)
        trades = engine.process_market_order(
            Side.SELL, 100, timestamp=2, market=self.market
        )

        self.assertEqual(trades, [])
        self.assertEqual(engine.inventory, 0)
        self.assertEqual(engine.active_orders, {})

    def test_execution_flattens_inventory_while_circuit_breaker_active(self):
        risk = RiskManager(max_inventory=50, max_order_size=10, max_drawdown=20.0)
        engine = ExecutionEngine(risk_manager=risk)
        engine.inventory = 8

        risk.update_drawdown(25.0, inventory=engine.inventory)
        self.assertTrue(risk.risk_off)

        quote = Quote(99.95, 100.05, 10, 10)
        engine.place_quotes(quote, timestamp=1, market=self.market)

        # Only SELL order of size 8 should be placed (no BUY order, no overshoot past 0)
        self.assertEqual(len(engine.active_orders), 1)
        resting = next(iter(engine.active_orders.values()))
        self.assertEqual(resting.side, Side.SELL)
        self.assertEqual(resting.quantity, 8)

    def test_run_simulation_trips_circuit_breaker_under_tight_drawdown(self):
        results = run_simulation(
            steps=200,
            seed=7,
            regime="volatile_shock",
            max_drawdown=5.0,
            cooldown_steps=0,
        )
        self.assertGreaterEqual(results["circuit_breaker_trips"], 1)
        self.assertTrue(results["risk_off"])


if __name__ == "__main__":
    unittest.main()
