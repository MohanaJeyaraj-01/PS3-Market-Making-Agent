
import unittest

from src.market_maker.models import (
    MarketState,
    Quote,
    Trade,
    Order,
    Side
)


class TestMarketModels(unittest.TestCase):

    def test_valid_market_state(self):
        market = MarketState(
            timestamp=1,
            best_bid=99.95,
            best_ask=100.05,
            last_trade_price=100.0,
            bid_size=20,
            ask_size=30
        )

        self.assertAlmostEqual(market.mid_price, 100.0)

    def test_rejects_crossed_market(self):
        with self.assertRaises(ValueError):
            MarketState(
                timestamp=1,
                best_bid=100.05,
                best_ask=99.95,
                last_trade_price=100.0,
                bid_size=20,
                ask_size=30
            )

    def test_rejects_invalid_order_flow_imbalance(self):
        with self.assertRaises(ValueError):
            MarketState(
                timestamp=1,
                best_bid=99.95,
                best_ask=100.05,
                last_trade_price=100.0,
                bid_size=20,
                ask_size=30,
                order_flow_imbalance=1.5
            )

    def test_rejects_invalid_quote(self):
        with self.assertRaises(ValueError):
            Quote(100.05, 99.95, 10, 10)

    def test_valid_trade(self):
        trade = Trade(
            order_id="ORD-1",
            side=Side.BUY,
            price=100.0,
            quantity=5,
            timestamp=1
        )

        self.assertEqual(trade.quantity, 5)

    def test_rejects_zero_quantity_trade(self):
        with self.assertRaises(ValueError):
            Trade(
                order_id="ORD-1",
                side=Side.BUY,
                price=100.0,
                quantity=0,
                timestamp=1
            )

    def test_order_remaining_quantity(self):
        order = Order(
            order_id="ORD-1",
            side=Side.BUY,
            price=99.95,
            quantity=10,
            timestamp=1,
            filled_quantity=4
        )

        self.assertEqual(order.remaining_quantity, 6)

    def test_rejects_invalid_order_quantity(self):
        with self.assertRaises(ValueError):
            Order(
                order_id="ORD-1",
                side=Side.BUY,
                price=99.95,
                quantity=0,
                timestamp=1
            )

    def test_rejects_bool_and_float_quantities(self):
        with self.assertRaises(ValueError):
            Quote(99.0, 101.0, True, 10)
        with self.assertRaises(ValueError):
            Quote(99.0, 101.0, 10.5, 10)
        with self.assertRaises(ValueError):
            Order("ORD-1", Side.BUY, 100.0, False, 1)
        with self.assertRaises(ValueError):
            Trade("ORD-1", Side.BUY, 100.0, 2.5, 1)

    def test_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            MarketState(1, 99.9, 100.1, float("nan"), 10, 10)
        with self.assertRaises(ValueError):
            Quote(99.0, float("inf"), 10, 10)
        with self.assertRaises(ValueError):
            Trade("ORD-1", Side.BUY, float("inf"), 5, 1)

    def test_order_status_quantity_invariants(self):
        from src.market_maker.models import OrderStatus

        partial = Order("ORD-1", Side.BUY, 99.95, 10, 1, filled_quantity=4)
        self.assertEqual(partial.status, OrderStatus.PARTIALLY_FILLED)

        with self.assertRaises(ValueError):
            Order(
                "ORD-2",
                Side.BUY,
                99.95,
                10,
                1,
                filled_quantity=4,
                status=OrderStatus.OPEN,
            )

        with self.assertRaises(ValueError):
            Order(
                "ORD-3",
                Side.BUY,
                99.95,
                10,
                1,
                filled_quantity=0,
                status=OrderStatus.PARTIALLY_FILLED,
            )

        with self.assertRaises(ValueError):
            Order(
                "ORD-4",
                Side.BUY,
                99.95,
                10,
                1,
                filled_quantity=1,
                status=OrderStatus.REJECTED,
            )


if __name__ == "__main__":
    unittest.main()
