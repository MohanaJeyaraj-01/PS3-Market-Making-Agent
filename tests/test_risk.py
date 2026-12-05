
import unittest

from src.market_maker.risk import RiskManager
from src.market_maker.models import Side


class TestRiskManager(unittest.TestCase):

    def setUp(self):
        self.risk = RiskManager(
            max_inventory=100,
            max_order_size=10
        )

    def test_normal_buy_order(self):
        allowed = self.risk.validate_order(
            Side.BUY, 10, inventory=0
        )
        self.assertEqual(allowed, 10)

    def test_order_size_is_capped(self):
        allowed = self.risk.validate_order(
            Side.BUY, 20, inventory=0
        )
        self.assertEqual(allowed, 10)

    def test_buy_is_reduced_near_inventory_limit(self):
        allowed = self.risk.validate_order(
            Side.BUY, 10, inventory=95
        )
        self.assertEqual(allowed, 5)

    def test_buy_blocked_at_inventory_limit(self):
        allowed = self.risk.validate_order(
            Side.BUY, 10, inventory=100
        )
        self.assertEqual(allowed, 0)

    def test_pending_buy_orders_are_accounted_for(self):
        allowed = self.risk.validate_order(
            Side.BUY, 10, inventory=50, pending_buy=45
        )
        self.assertEqual(allowed, 5)

    def test_sell_is_reduced_near_negative_limit(self):
        allowed = self.risk.validate_order(
            Side.SELL, 10, inventory=-95
        )
        self.assertEqual(allowed, 5)

    def test_sell_blocked_at_negative_limit(self):
        allowed = self.risk.validate_order(
            Side.SELL, 10, inventory=-100
        )
        self.assertEqual(allowed, 0)

    def test_sell_order_with_positive_inventory(self):
        allowed = self.risk.validate_order(
            Side.SELL, 10, inventory=95
        )
        self.assertEqual(allowed, 10)

    def test_pending_sell_orders_are_accounted_for(self):
        allowed = self.risk.validate_order(
            Side.SELL, 10, inventory=-50, pending_sell=45
        )
        self.assertEqual(allowed, 5)

    def test_risk_reducing_orders_allowed_when_over_limit(self):
        self.assertEqual(
            self.risk.validate_order(Side.BUY, 10, inventory=120), 0
        )
        self.assertEqual(
            self.risk.validate_order(Side.SELL, 10, inventory=120), 10
        )
        self.assertEqual(
            self.risk.validate_order(Side.SELL, 10, inventory=-120), 0
        )
        self.assertEqual(
            self.risk.validate_order(Side.BUY, 10, inventory=-120), 10
        )

    def test_rejects_bool_and_float_inputs(self):
        with self.assertRaises(ValueError):
            self.risk.validate_order(Side.BUY, True, 0)
        with self.assertRaises(ValueError):
            self.risk.validate_order(Side.BUY, 5, False)
        with self.assertRaises(ValueError):
            self.risk.validate_order(Side.BUY, 5.5, 0)

    def test_price_collar_validation(self):
        from src.market_maker.models import MarketState

        collared = RiskManager(max_price_deviation_pct=0.05)
        market = MarketState(1, 99.95, 100.05, 100.0, 20, 20)
        self.assertTrue(collared.validate_price(102.0, market))
        self.assertFalse(collared.validate_price(120.0, market))

    def test_circuit_breaker_blocks_risk_increasing_but_allows_unwinding(self):
        risk = RiskManager(max_inventory=100, max_order_size=10, max_drawdown=50.0)
        self.assertFalse(risk.risk_off)

        # Breach drawdown threshold
        self.assertTrue(risk.update_drawdown(50.0, inventory=15))
        self.assertTrue(risk.risk_off)
        self.assertEqual(risk.circuit_breaker_trips, 1)

        # Flat inventory: block both sides
        self.assertEqual(risk.validate_order(Side.BUY, 10, inventory=0), 0)
        self.assertEqual(risk.validate_order(Side.SELL, 10, inventory=0), 0)

        # Long inventory: block BUY, allow SELL capped to flatten without flipping short
        self.assertEqual(risk.validate_order(Side.BUY, 10, inventory=6), 0)
        self.assertEqual(risk.validate_order(Side.SELL, 10, inventory=6), 6)
        self.assertEqual(
            risk.validate_order(Side.SELL, 10, inventory=6, pending_sell=4), 2
        )

        # Short inventory: block SELL, allow BUY capped to flatten without flipping long
        self.assertEqual(risk.validate_order(Side.SELL, 10, inventory=-4), 0)
        self.assertEqual(risk.validate_order(Side.BUY, 10, inventory=-4), 4)
        self.assertEqual(
            risk.validate_order(Side.BUY, 10, inventory=-4, pending_buy=3), 1
        )

    def test_circuit_breaker_manual_reset_and_cooldown_recovery(self):
        # Manual mode (cooldown_steps=0): remains risk_off until explicit safe reset
        manual = RiskManager(max_drawdown=50.0, cooldown_steps=0)
        manual.update_drawdown(60.0, inventory=0)
        manual.update_drawdown(10.0, inventory=0)
        self.assertTrue(manual.risk_off)

        with self.assertRaises(ValueError):
            manual.reset_circuit_breaker(current_drawdown=50.0)
        manual.reset_circuit_breaker(current_drawdown=10.0)
        self.assertFalse(manual.risk_off)

        # Cooldown mode (cooldown_steps=3): recovers only after 3 safe steps
        auto = RiskManager(max_inventory=20, max_drawdown=50.0, cooldown_steps=3)
        auto.update_drawdown(55.0, inventory=5)
        self.assertTrue(auto.risk_off)

        # Over-limit inventory pauses recovery even if drawdown is below threshold
        auto.update_drawdown(10.0, inventory=25)
        self.assertTrue(auto.risk_off)

        auto.update_drawdown(10.0, inventory=5)
        self.assertTrue(auto.risk_off)
        auto.update_drawdown(10.0, inventory=5)
        self.assertTrue(auto.risk_off)
        auto.update_drawdown(10.0, inventory=5)
        self.assertFalse(auto.risk_off)

    def test_rejects_invalid_circuit_breaker_params(self):
        with self.assertRaises(ValueError):
            RiskManager(max_drawdown=0.0)
        with self.assertRaises(ValueError):
            RiskManager(cooldown_steps=-1)
        with self.assertRaises(ValueError):
            self.risk.update_drawdown(-1.0)


if __name__ == "__main__":
    unittest.main()
