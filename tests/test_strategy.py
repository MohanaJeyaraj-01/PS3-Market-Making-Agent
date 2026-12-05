
import unittest

from src.market_maker.simulator import MarketSimulator
from src.market_maker.strategy import MarketMakingStrategy


class TestMarketMakingStrategy(unittest.TestCase):

    def setUp(self):
        self.simulator = MarketSimulator(seed=42)
        self.market = self.simulator.step()
        self.strategy = MarketMakingStrategy()

    def test_quote_has_valid_prices(self):
        quote = self.strategy.generate_quote(self.market)

        self.assertGreater(quote.bid_price, 0)
        self.assertGreater(quote.ask_price, quote.bid_price)

    def test_positive_inventory_shifts_quotes_down(self):
        normal_quote = self.strategy.generate_quote(
            self.market, inventory=0
        )
        inventory_quote = self.strategy.generate_quote(
            self.market, inventory=20
        )

        self.assertLess(
            inventory_quote.bid_price,
            normal_quote.bid_price
        )
        self.assertLess(
            inventory_quote.ask_price,
            normal_quote.ask_price
        )

    def test_negative_inventory_shifts_quotes_up(self):
        normal_quote = self.strategy.generate_quote(
            self.market, inventory=0
        )
        inventory_quote = self.strategy.generate_quote(
            self.market, inventory=-20
        )

        self.assertGreater(
            inventory_quote.bid_price,
            normal_quote.bid_price
        )
        self.assertGreater(
            inventory_quote.ask_price,
            normal_quote.ask_price
        )

    def test_higher_volatility_widens_spread(self):
        from dataclasses import replace

        calm_market = replace(self.market, volatility=0.001)
        volatile_market = replace(self.market, volatility=0.01)

        calm_spread = self.strategy.calculate_spread(calm_market)
        volatile_spread = self.strategy.calculate_spread(
            volatile_market
        )

        self.assertGreater(volatile_spread, calm_spread)

    def test_inventory_reduces_quote_quantity(self):
        normal_quote = self.strategy.generate_quote(
            self.market, inventory=0
        )
        high_inventory_quote = self.strategy.generate_quote(
            self.market, inventory=80
        )

        self.assertLessEqual(
            high_inventory_quote.bid_quantity,
            normal_quote.bid_quantity
        )

    def test_quote_prices_are_ordered(self):
        for inventory in [-100, -50, 0, 50, 100]:
            quote = self.strategy.generate_quote(
                self.market, inventory=inventory
            )
            self.assertLess(quote.bid_price, quote.ask_price)

    
    def test_positive_inventory_reduces_buy_quantity(self):
        quote = self.strategy.generate_quote(
            self.market, inventory=80
        )

        self.assertLess(
            quote.bid_quantity,
            quote.ask_quantity
        )

    def test_negative_inventory_reduces_sell_quantity(self):
        quote = self.strategy.generate_quote(
            self.market, inventory=-80
        )

        self.assertGreater(
            quote.bid_quantity,
            quote.ask_quantity
        )

    def test_zero_inventory_has_equal_quantities(self):
        quote = self.strategy.generate_quote(
            self.market, inventory=0
        )

        self.assertEqual(
            quote.bid_quantity,
            quote.ask_quantity
        )

    def test_fair_value_microprice_and_ofi(self):
        from src.market_maker.models import MarketState

        market = MarketState(
            timestamp=1,
            best_bid=99.90,
            best_ask=100.10,
            last_trade_price=100.0,
            bid_size=30,
            ask_size=10,
            order_flow_imbalance=0.5,
        )
        expected_micro = (100.10 * 30 + 99.90 * 10) / 40
        expected_fv = expected_micro + 0.5 * 0.01 * 2.0
        self.assertAlmostEqual(
            self.strategy.calculate_fair_value(market), expected_fv
        )

        zero_depth = MarketState(1, 99.90, 100.10, 100.0, 0, 0, order_flow_imbalance=0.0)
        self.assertAlmostEqual(self.strategy.calculate_fair_value(zero_depth), 100.0)

    def test_toxicity_widens_spread(self):
        from dataclasses import replace

        calm = replace(self.market, order_flow_imbalance=0.0)
        toxic = replace(self.market, order_flow_imbalance=0.9)
        self.assertGreater(
            self.strategy.calculate_spread(toxic),
            self.strategy.calculate_spread(calm),
        )

    def test_low_price_high_inventory_clamps_quote_safely(self):
        from src.market_maker.models import MarketState

        low_market = MarketState(1, 0.05, 0.15, 0.10, 10, 10, volatility=0.1)
        quote = self.strategy.generate_quote(low_market, inventory=100)
        self.assertGreaterEqual(quote.bid_price, self.strategy.tick_size)
        self.assertGreater(quote.ask_price, quote.bid_price)

    def test_rejects_bool_inventory(self):
        with self.assertRaises(ValueError):
            self.strategy.generate_quote(self.market, inventory=True)

    def test_ewma_volatility_adapts_to_shocks_and_decays(self):
        from src.market_maker.models import MarketState

        strategy = MarketMakingStrategy(ewma_alpha=0.5)
        calm = MarketState(1, 99.95, 100.05, 100.0, 20, 20, volatility=0.001)
        strategy.generate_quote(calm)
        baseline_vol = strategy.ewma_volatility

        # Same timestamp should not double-update EWMA
        strategy.generate_quote(calm)
        self.assertEqual(strategy.ewma_volatility, baseline_vol)

        # Price shock increases EWMA volatility and spread
        shock = MarketState(2, 102.95, 103.05, 103.0, 20, 20, volatility=0.001)
        strategy.generate_quote(shock)
        shock_vol = strategy.ewma_volatility
        self.assertGreater(shock_vol, baseline_vol)

        # Subsequent calm ticks decay EWMA volatility downward
        for t in range(3, 15):
            calm_t = MarketState(t, 102.95, 103.05, 103.0, 20, 20, volatility=0.001)
            strategy.generate_quote(calm_t)
        self.assertLess(strategy.ewma_volatility, shock_vol)

    def test_rolling_toxicity_responds_to_persistent_signed_ofi(self):
        from src.market_maker.models import MarketState

        persistent_strat = MarketMakingStrategy(toxicity_window=5)
        alternating_strat = MarketMakingStrategy(toxicity_window=5)

        for t in range(1, 7):
            m_persist = MarketState(
                t, 99.95, 100.05, 100.0, 20, 20, order_flow_imbalance=0.8
            )
            alt_ofi = 0.8 if t % 2 == 0 else -0.8
            m_alt = MarketState(
                t, 99.95, 100.05, 100.0, 20, 20, order_flow_imbalance=alt_ofi
            )
            persistent_strat.update_toxicity(m_persist)
            alternating_strat.update_toxicity(m_alt)

        self.assertGreater(
            persistent_strat.toxicity_score, alternating_strat.toxicity_score
        )

    def test_post_fill_markout_is_causal_and_defensive(self):
        from src.market_maker.models import MarketState, Side, Trade

        strategy = MarketMakingStrategy(markout_horizon=5.0, markout_multiplier=1.0)
        m1 = MarketState(1, 99.95, 100.05, 100.0, 20, 20, volatility=0.002)
        buy_fill = Trade("ORD-1", Side.BUY, 100.0, 5, timestamp=1)
        q1 = strategy.generate_quote(m1, inventory=0, trades=[buy_fill])
        spread_before = q1.ask_price - q1.bid_price

        # Before horizon (t=3 < 1 + 5), markout must not mature yet
        m3 = MarketState(3, 99.45, 99.55, 99.5, 20, 20, volatility=0.002)
        strategy.generate_quote(m3, inventory=0)
        self.assertEqual(len(strategy.realized_markouts), 0)
        self.assertEqual(strategy.adverse_selection_score, 0.0)

        # At t=6 (>= 1 + 5), adverse selection markout (-0.50) matures causally
        m6 = MarketState(6, 99.45, 99.55, 99.5, 20, 20, volatility=0.002)
        q6 = strategy.generate_quote(m6, inventory=0)
        self.assertEqual(len(strategy.realized_markouts), 1)
        self.assertAlmostEqual(strategy.realized_markouts[0], -0.5)
        self.assertGreater(strategy.adverse_selection_score, 0.0)
        self.assertGreater(q6.ask_price - q6.bid_price, spread_before)
        self.assertLess(q6.bid_quantity, strategy.base_quantity)

    def test_normal_conditions_produce_competitive_quotes_near_touch(self):
        from src.market_maker.models import MarketState

        strategy = MarketMakingStrategy()
        normal_market = MarketState(
            1, 99.95, 100.05, 100.0, 50, 50, volatility=0.002, order_flow_imbalance=0.0
        )
        quote = strategy.generate_quote(normal_market, inventory=0)

        self.assertLessEqual(abs(quote.bid_price - normal_market.best_bid), 0.02)
        self.assertLessEqual(abs(quote.ask_price - normal_market.best_ask), 0.02)
        self.assertEqual(quote.bid_quantity, strategy.base_quantity)
        self.assertEqual(quote.ask_quantity, strategy.base_quantity)

    def test_stress_widens_spread_and_reduces_quote_size(self):
        from src.market_maker.models import MarketState

        calm_strategy = MarketMakingStrategy()
        calm_market = MarketState(
            1, 99.95, 100.05, 100.0, 50, 50, volatility=0.002, order_flow_imbalance=0.0
        )
        calm_quote = calm_strategy.generate_quote(calm_market, inventory=0)

        vol_strategy = MarketMakingStrategy()
        high_vol_market = MarketState(
            1, 99.95, 100.05, 100.0, 50, 50, volatility=0.02, order_flow_imbalance=0.0
        )
        high_vol_quote = vol_strategy.generate_quote(high_vol_market, inventory=0)

        self.assertGreater(
            high_vol_quote.ask_price - high_vol_quote.bid_price,
            calm_quote.ask_price - calm_quote.bid_price,
        )
        self.assertLess(high_vol_quote.bid_quantity, calm_quote.bid_quantity)
        self.assertLess(high_vol_quote.ask_quantity, calm_quote.ask_quantity)

        tox_strategy = MarketMakingStrategy()
        toxic_quote = None
        price = 100.0
        flow_pattern = [0.2, 0.8, 0.4, 0.9, 0.3, 0.7]
        for t in range(1, 16):
            # Positive OFI followed by proportionate positive returns is
            # evidence of predictive/informed flow.
            ofi = flow_pattern[(t - 1) % len(flow_pattern)]
            price *= 1.0 + ofi * 0.001
            toxic_market = MarketState(
                t, price - 0.05, price + 0.05, price, 50, 50,
                volatility=0.002, order_flow_imbalance=ofi
            )
            toxic_quote = tox_strategy.generate_quote(toxic_market, inventory=0)

        self.assertGreater(
            toxic_quote.ask_price - toxic_quote.bid_price,
            calm_quote.ask_price - calm_quote.bid_price,
        )
        self.assertLess(toxic_quote.bid_quantity, calm_quote.bid_quantity)
        self.assertLess(toxic_quote.ask_quantity, calm_quote.ask_quantity)

    def test_high_ofi_without_predictive_returns_is_less_toxic(self):
        from src.market_maker.models import MarketState

        strategy = MarketMakingStrategy()
        price = 100.0
        flow_pattern = [0.2, 0.8, 0.4, 0.9, 0.3, 0.7]
        for t in range(1, 16):
            # OFI magnitude varies, but returns alternate direction, so flow
            # has no stable positive predictive relationship.
            ofi = flow_pattern[(t - 1) % len(flow_pattern)]
            price *= 1.0 + (0.001 if t % 2 else -0.001)
            market = MarketState(
                t, price - 0.05, price + 0.05, price, 50, 50,
                volatility=0.002, order_flow_imbalance=ofi
            )
            strategy.generate_quote(market)

        self.assertEqual(strategy.flow_predictability_score, 0.0)

    def test_flow_predictability_detects_directional_information(self):
        from src.market_maker.models import MarketState

        strategy = MarketMakingStrategy()
        price = 100.0
        flow_pattern = [0.2, 0.8, 0.4, 0.9, 0.3, 0.7]
        for t in range(1, 16):
            ofi = flow_pattern[(t - 1) % len(flow_pattern)]
            price *= 1.0 + ofi * 0.001
            market = MarketState(
                t, price - 0.05, price + 0.05, price, 50, 50,
                volatility=0.002, order_flow_imbalance=ofi
            )
            strategy.generate_quote(market)

        self.assertGreater(strategy.flow_predictability_score, 0.5)

    def test_rejects_invalid_phase3_parameters(self):
        with self.assertRaises(ValueError):
            MarketMakingStrategy(ewma_alpha=0.0)
        with self.assertRaises(ValueError):
            MarketMakingStrategy(markout_horizon=-1.0)
        with self.assertRaises(ValueError):
            MarketMakingStrategy(min_size_factor=1.5)
        with self.assertRaises(ValueError):
            MarketMakingStrategy(markout_decay_rate=-0.1)
        with self.assertRaises(ValueError):
            MarketMakingStrategy(markout_decay_rate=float("nan"))
        with self.assertRaises(ValueError):
            self.strategy.record_trade("not-a-trade")

    def test_adverse_selection_score_decays_over_simulation_time_and_recovers(self):
        from src.market_maker.models import MarketState, Side, Trade

        strategy = MarketMakingStrategy(
            markout_horizon=5.0,
            markout_decay_rate=0.30,
            markout_multiplier=1.0,
        )
        m1 = MarketState(1, 99.95, 100.05, 100.0, 50, 50, volatility=0.002)
        baseline_quote = strategy.generate_quote(m1, inventory=0)
        baseline_spread = baseline_quote.ask_price - baseline_quote.bid_price
        strategy.record_trade(Trade("ORD-1", Side.BUY, 100.0, 5, timestamp=1))

        # Mature an adverse fill at t=6 (-0.60 markout)
        m6 = MarketState(6, 99.35, 99.45, 99.4, 50, 50, volatility=0.002)
        q6 = strategy.generate_quote(m6, inventory=0)
        peak_adverse = strategy.adverse_selection_score
        self.assertAlmostEqual(peak_adverse, 0.60)
        self.assertGreater(q6.ask_price - q6.bid_price, baseline_spread)

        # Repeated calls at the same timestamp must not decay multiple times
        strategy.generate_quote(m6, inventory=0)
        strategy.generate_quote(m6, inventory=0)
        self.assertAlmostEqual(strategy.adverse_selection_score, peak_adverse)

        # Advancing timestamps without new trades decays score and recovers quotes
        for t in range(7, 35):
            calm_t = MarketState(t, 99.35, 99.45, 99.4, 50, 50, volatility=0.002)
            recovered_quote = strategy.generate_quote(calm_t, inventory=0)

        self.assertLess(strategy.adverse_selection_score, 0.01)
        self.assertLessEqual(
            recovered_quote.ask_price - recovered_quote.bid_price,
            baseline_spread + 0.02,
        )
        self.assertEqual(recovered_quote.bid_quantity, strategy.base_quantity)

    def test_new_adverse_markout_raises_decayed_score_and_positive_markouts_stay_non_negative(self):
        from src.market_maker.models import MarketState, Side, Trade

        strategy = MarketMakingStrategy(
            markout_horizon=2.0,
            markout_ewma_alpha=0.5,
            markout_decay_rate=0.5,
        )
        m1 = MarketState(1, 99.95, 100.05, 100.0, 50, 50)
        strategy.generate_quote(m1)
        strategy.record_trade(Trade("ORD-1", Side.BUY, 100.0, 5, timestamp=1))

        # Favorable markout (+0.40) -> adverse_selection_score must stay 0.0
        m3 = MarketState(3, 100.35, 100.45, 100.4, 50, 50)
        strategy.generate_quote(m3)
        self.assertEqual(strategy.adverse_selection_score, 0.0)

        # Let positive ewma_markout decay, then mature an adverse sell fill
        for t in range(4, 12):
            strategy.generate_quote(MarketState(t, 100.35, 100.45, 100.4, 50, 50))
        strategy.record_trade(Trade("ORD-2", Side.SELL, 100.4, 5, timestamp=11))

        m13 = MarketState(13, 100.95, 101.05, 101.0, 50, 50)
        strategy.generate_quote(m13)
        self.assertGreater(strategy.adverse_selection_score, 0.2)

    def test_zero_decay_rate_disables_decay(self):
        from src.market_maker.models import MarketState, Side, Trade

        strategy = MarketMakingStrategy(markout_horizon=2.0, markout_decay_rate=0.0)
        strategy.generate_quote(MarketState(1, 99.95, 100.05, 100.0, 50, 50))
        strategy.record_trade(Trade("ORD-1", Side.BUY, 100.0, 5, timestamp=1))
        strategy.generate_quote(MarketState(3, 99.45, 99.55, 99.5, 50, 50))
        score_at_3 = strategy.adverse_selection_score

        strategy.generate_quote(MarketState(20, 99.45, 99.55, 99.5, 50, 50))
        self.assertAlmostEqual(strategy.adverse_selection_score, score_at_3)


if __name__ == "__main__":
    unittest.main()
