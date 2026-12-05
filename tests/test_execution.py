
import unittest

from src.market_maker.execution import ExecutionEngine
from src.market_maker.models import Quote, Side, OrderStatus


class TestExecutionEngine(unittest.TestCase):

    def setUp(self):
        self.engine = ExecutionEngine()
        self.quote = Quote(
            bid_price=99.95,
            ask_price=100.05,
            bid_quantity=10,
            ask_quantity=10
        )

    def test_places_buy_and_sell_orders(self):
        self.engine.place_quotes(self.quote, timestamp=1)

        self.assertEqual(len(self.engine.active_orders), 2)

    def test_partial_fill_updates_inventory_and_cash(self):
        self.engine.place_quotes(self.quote, timestamp=1)

        trades = self.engine.process_market_order(
            Side.SELL, 4, timestamp=2
        )

        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].quantity, 4)
        self.assertEqual(self.engine.inventory, 4)
        self.assertAlmostEqual(self.engine.cash, -399.8)

    def test_remaining_quantity_after_partial_fill(self):
        self.engine.place_quotes(self.quote, timestamp=1)

        self.engine.process_market_order(
            Side.SELL, 4, timestamp=2
        )

        pending_buy, pending_sell = (
            self.engine.get_pending_quantities()
        )

        self.assertEqual(pending_buy, 6)
        self.assertEqual(pending_sell, 10)

    def test_fully_filled_order_is_removed(self):
        self.engine.place_quotes(self.quote, timestamp=1)

        self.engine.process_market_order(
            Side.SELL, 10, timestamp=2
        )

        self.assertEqual(self.engine.inventory, 10)
        self.assertEqual(len(self.engine.active_orders), 1)

    def test_cancel_all_orders(self):
        self.engine.place_quotes(self.quote, timestamp=1)
        self.engine.cancel_all_orders()

        self.assertEqual(len(self.engine.active_orders), 0)

    def test_new_quotes_replace_old_orders(self):
        self.engine.place_quotes(self.quote, timestamp=1)

        new_quote = Quote(99.90, 100.10, 5, 5)
        self.engine.place_quotes(new_quote, timestamp=2)

        self.assertEqual(len(self.engine.active_orders), 2)

        for order in self.engine.active_orders.values():
            self.assertEqual(order.timestamp, 2)

    def test_inventory_limit_is_respected(self):
        engine = ExecutionEngine()
        engine.inventory = 95

        engine.place_quotes(self.quote, timestamp=1)

        buy_orders = [
            order for order in engine.active_orders.values()
            if order.side == Side.BUY
        ]

        self.assertEqual(len(buy_orders), 1)
        self.assertEqual(buy_orders[0].quantity, 5)

    
    def test_inventory_never_exceeds_positive_limit(self):
        engine = ExecutionEngine()
        engine.inventory = 95

        for timestamp in range(1, 101):
            engine.place_quotes(self.quote, timestamp)

            engine.process_market_order(
                Side.SELL, 10, timestamp
            )

            engine.process_market_order(
                Side.BUY, 10, timestamp
            )

            self.assertLessEqual(engine.inventory, 100)

        self.assertLessEqual(engine.inventory, 100)

    def test_inventory_never_exceeds_negative_limit(self):
        engine = ExecutionEngine()
        engine.inventory = -95

        for timestamp in range(1, 101):
            engine.place_quotes(self.quote, timestamp)

            engine.process_market_order(
                Side.BUY, 10, timestamp
            )

            engine.process_market_order(
                Side.SELL, 10, timestamp
            )

            self.assertGreaterEqual(engine.inventory, -100)

        self.assertGreaterEqual(engine.inventory, -100)

    def test_no_buy_order_at_positive_inventory_limit(self):
        engine = ExecutionEngine()
        engine.inventory = 100

        engine.place_quotes(self.quote, timestamp=1)

        buy_orders = [
            order for order in engine.active_orders.values()
            if order.side == Side.BUY
        ]

        self.assertEqual(len(buy_orders), 0)


if __name__ == "__main__":
    unittest.main()
