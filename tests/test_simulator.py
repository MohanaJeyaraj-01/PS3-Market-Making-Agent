
import unittest

from src.market_maker.simulator import MarketSimulator


class TestMarketSimulator(unittest.TestCase):

    def test_same_seed_produces_same_market_data(self):
        simulator1 = MarketSimulator(seed=42)
        simulator2 = MarketSimulator(seed=42)

        for _ in range(10):
            market1 = simulator1.step()
            market2 = simulator2.step()

            self.assertEqual(market1, market2)

    def test_different_seeds_produce_different_market_data(self):
        simulator1 = MarketSimulator(seed=42)
        simulator2 = MarketSimulator(seed=99)

        market1 = simulator1.step()
        market2 = simulator2.step()

        self.assertNotEqual(market1, market2)

    def test_market_prices_are_positive(self):
        simulator = MarketSimulator(seed=42)

        for _ in range(100):
            market = simulator.step()

            self.assertGreater(market.best_bid, 0)
            self.assertGreater(market.best_ask, 0)
            self.assertGreater(market.mid_price, 0)

    def test_bid_is_always_below_ask(self):
        simulator = MarketSimulator(seed=42)

        for _ in range(100):
            market = simulator.step()

            self.assertLess(
                market.best_bid,
                market.best_ask
            )

    def test_market_sizes_are_non_negative(self):
        simulator = MarketSimulator(seed=42)

        for _ in range(100):
            market = simulator.step()

            self.assertGreaterEqual(market.bid_size, 0)
            self.assertGreaterEqual(market.ask_size, 0)

    def test_order_flow_imbalance_is_valid(self):
        simulator = MarketSimulator(seed=42)

        for _ in range(100):
            market = simulator.step()

            self.assertGreaterEqual(
                market.order_flow_imbalance, -1
            )
            self.assertLessEqual(
                market.order_flow_imbalance, 1
            )

    def test_timestamps_increase(self):
        simulator = MarketSimulator(seed=42)

        previous_timestamp = -1

        for _ in range(20):
            market = simulator.step()

            self.assertGreater(
                market.timestamp,
                previous_timestamp
            )

            previous_timestamp = market.timestamp

    def test_next_market_order_returns_valid_side_and_quantity(self):
        from src.market_maker.models import Side

        simulator = MarketSimulator(seed=42)
        simulator.step()
        side, qty = simulator.next_market_order()
        self.assertIn(side, (Side.BUY, Side.SELL))
        self.assertIsInstance(qty, int)
        self.assertGreaterEqual(qty, 1)

    def test_run_generates_requested_steps(self):
        simulator = MarketSimulator(seed=42)
        states = simulator.run(steps=15)
        self.assertEqual(len(states), 15)

    def test_rejects_invalid_constructor_params(self):
        with self.assertRaises(ValueError):
            MarketSimulator(initial_price=0)
        with self.assertRaises(ValueError):
            MarketSimulator(volatility=-0.1)
        with self.assertRaises(ValueError):
            MarketSimulator(regime="unknown_regime")
        with self.assertRaises(ValueError):
            MarketSimulator(ofi_window=0)

    def test_ofi_tracks_rolling_aggressive_volume_separate_from_book_imbalance(self):
        from src.market_maker.models import Side

        simulator = MarketSimulator(seed=42, ofi_window=3)
        state1 = simulator.step()
        self.assertEqual(state1.order_flow_imbalance, 0.0)
        expected_book_imb = (state1.bid_size - state1.ask_size) / (
            state1.bid_size + state1.ask_size
        )
        self.assertAlmostEqual(state1.book_imbalance, expected_book_imb)

        simulator.record_aggressive_order(Side.BUY, 10)
        state2 = simulator.step()
        self.assertAlmostEqual(state2.order_flow_imbalance, 1.0)

        simulator.record_aggressive_order(Side.SELL, 10)
        state3 = simulator.step()
        self.assertAlmostEqual(state3.order_flow_imbalance, 0.0)

        # Rolling window size=3: [BUY 10, SELL 10, SELL 20] -> -20 / 40 = -0.5
        simulator.record_aggressive_order(Side.SELL, 20)
        state4 = simulator.step()
        self.assertAlmostEqual(state4.order_flow_imbalance, -0.5)

        # Next BUY 10 evicts first BUY 10 -> [SELL 10, SELL 20, BUY 10] -> -20 / 40 = -0.5
        simulator.record_aggressive_order(Side.BUY, 10)
        state5 = simulator.step()
        self.assertAlmostEqual(state5.order_flow_imbalance, -0.5)

    def test_reproducibility_across_all_regimes(self):
        from src.market_maker.models import MarketRegime

        for regime in MarketRegime:
            sim1 = MarketSimulator(
                seed=123, regime=regime, regime_transition_probability=0.1
            )
            sim2 = MarketSimulator(
                seed=123, regime=regime.value, regime_transition_probability=0.1
            )
            for _ in range(30):
                self.assertEqual(sim1.step(), sim2.step())
                self.assertEqual(sim1.next_market_order(), sim2.next_market_order())

    def test_volatile_shock_widens_spread_and_increases_volatility(self):
        from src.market_maker.models import MarketRegime

        normal = MarketSimulator(seed=7, regime=MarketRegime.NORMAL)
        shock = MarketSimulator(seed=7, regime=MarketRegime.VOLATILE_SHOCK)

        normal_states = normal.run(100)
        shock_states = shock.run(100)

        avg_normal_spread = sum(s.spread for s in normal_states) / len(normal_states)
        avg_shock_spread = sum(s.spread for s in shock_states) / len(shock_states)
        avg_normal_vol = sum(s.volatility for s in normal_states) / len(normal_states)
        avg_shock_vol = sum(s.volatility for s in shock_states) / len(shock_states)

        self.assertGreater(avg_shock_spread, avg_normal_spread)
        self.assertGreater(avg_shock_vol, avg_normal_vol)

    def test_informed_toxic_flow_correlates_with_future_price_without_leaking(self):
        from src.market_maker.models import MarketRegime, Side

        sim = MarketSimulator(
            seed=21,
            regime=MarketRegime.INFORMED_TOXIC,
            informed_flow_probability=1.0,
            informed_drift_scale=0.008,
            volatility=0.0005,
        )

        # Zero leakage check: state(t) is identical before next_market_order(t)
        sim_ref = MarketSimulator(
            seed=21,
            regime=MarketRegime.INFORMED_TOXIC,
            informed_flow_probability=1.0,
            informed_drift_scale=0.008,
            volatility=0.0005,
        )
        self.assertEqual(sim.step(), sim_ref.step())

        buy_next_returns = []
        sell_next_returns = []
        prev_mid = sim.mid_price
        for _ in range(100):
            side, _ = sim.next_market_order()
            self.assertEqual(sim.last_order_type, "informed")
            sim.step()
            ret = (sim.mid_price - prev_mid) / prev_mid
            if side == Side.BUY:
                buy_next_returns.append(ret)
            else:
                sell_next_returns.append(ret)
            prev_mid = sim.mid_price

        self.assertGreater(len(buy_next_returns), 10)
        self.assertGreater(len(sell_next_returns), 10)
        mean_buy_ret = sum(buy_next_returns) / len(buy_next_returns)
        mean_sell_ret = sum(sell_next_returns) / len(sell_next_returns)
        self.assertGreater(mean_buy_ret, 0.0)
        self.assertLess(mean_sell_ret, 0.0)

    def test_adversarial_sweeper_consumes_multiple_depth_levels(self):
        from src.market_maker.execution import ExecutionEngine
        from src.market_maker.models import MarketRegime, Quote, Side
        from src.market_maker.risk import RiskManager

        sim = MarketSimulator(
            seed=9,
            regime=MarketRegime.ADVERSARIAL_SWEEPER,
            sweeper_probability=1.0,
            sweeper_extra_levels=3,
            depth_per_tick=20,
        )
        engine = ExecutionEngine(
            risk_manager=RiskManager(max_inventory=200, max_order_size=50),
            depth_per_tick=20,
            queue_ahead_fraction=1.0,
        )

        swept_behind_touch = False
        for _ in range(30):
            market = sim.step()
            # Quote 1 tick behind touch on both sides
            quote = Quote(
                bid_price=max(sim.tick_size, round(market.best_bid - sim.tick_size, 8)),
                ask_price=round(market.best_ask + sim.tick_size, 8),
                bid_quantity=5,
                ask_quantity=5,
            )
            engine.place_quotes(quote, market.timestamp, market=market)
            side, qty = sim.next_market_order()
            self.assertEqual(sim.last_order_type, "sweeper")
            touch_depth = market.ask_size if side == Side.BUY else market.bid_size
            self.assertGreater(qty, touch_depth)
            trades = engine.process_market_order(
                side, qty, market.timestamp, market=market
            )
            if trades:
                swept_behind_touch = True
                break

        self.assertTrue(swept_behind_touch)


if __name__ == "__main__":
    unittest.main()
