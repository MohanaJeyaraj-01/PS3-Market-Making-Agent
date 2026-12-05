
from collections import deque
import random
import math
from typing import Tuple, Union

from src.market_maker.models import (
    MarketRegime,
    MarketState,
    Side,
    validate_finite_float,
    validate_int,
)


_REGIME_PARAMS = {
    MarketRegime.NORMAL: {
        "vol_mult": 1.0,
        "spread_mult": 1.0,
        "jump_prob": 0.0,
    },
    MarketRegime.VOLATILE_SHOCK: {
        "vol_mult": 3.0,
        "spread_mult": 1.8,
        "jump_prob": None,  # uses instance shock_jump_probability
    },
    MarketRegime.INFORMED_TOXIC: {
        "vol_mult": 1.5,
        "spread_mult": 1.5,
        "jump_prob": 0.0,
    },
    MarketRegime.ADVERSARIAL_SWEEPER: {
        "vol_mult": 1.25,
        "spread_mult": 1.3,
        "jump_prob": 0.02,
    },
}


def _normalize_regime(regime: Union[str, MarketRegime]) -> MarketRegime:
    if isinstance(regime, MarketRegime):
        return regime
    if isinstance(regime, str):
        try:
            return MarketRegime(regime.strip().lower())
        except ValueError as exc:
            raise ValueError(f"Unsupported market regime: {regime}") from exc
    raise ValueError("regime must be a MarketRegime or string")


class MarketSimulator:
    """
    Seed-controlled synthetic market simulator supporting adversarial regimes,
    rolling signed order-flow imbalance (OFI) separate from L1 book imbalance,
    volatility shocks/jumps, dynamic spread widening, informed toxic flow,
    and multi-level sweeper orders.
    """

    def __init__(
        self,
        initial_price=100.0,
        tick_size=0.01,
        base_spread=0.10,
        volatility=0.002,
        seed=42,
        regime: Union[str, MarketRegime] = MarketRegime.NORMAL,
        ofi_window: int = 20,
        shock_volatility_multiplier: float = 3.0,
        shock_jump_probability: float = 0.15,
        shock_jump_scale: float = 0.012,
        informed_flow_probability: float = 0.70,
        informed_drift_scale: float = 0.004,
        sweeper_probability: float = 0.35,
        sweeper_extra_levels: int = 3,
        depth_per_tick: int = 20,
        stress_spread_multiplier: float = 2.5,
        regime_transition_probability: float = 0.0,
    ):
        validate_finite_float(initial_price, "initial_price", strictly_positive=True)
        validate_finite_float(tick_size, "tick_size", strictly_positive=True)
        validate_finite_float(base_spread, "base_spread", strictly_positive=True)
        validate_finite_float(volatility, "volatility", min_value=0.0)
        validate_int(ofi_window, "ofi_window", min_value=1)
        validate_finite_float(
            shock_volatility_multiplier, "shock_volatility_multiplier", min_value=1.0
        )
        validate_finite_float(
            shock_jump_probability,
            "shock_jump_probability",
            min_value=0.0,
            max_value=1.0,
        )
        validate_finite_float(shock_jump_scale, "shock_jump_scale", min_value=0.0)
        validate_finite_float(
            informed_flow_probability,
            "informed_flow_probability",
            min_value=0.0,
            max_value=1.0,
        )
        validate_finite_float(
            informed_drift_scale, "informed_drift_scale", min_value=0.0
        )
        validate_finite_float(
            sweeper_probability, "sweeper_probability", min_value=0.0, max_value=1.0
        )
        validate_int(sweeper_extra_levels, "sweeper_extra_levels", min_value=1)
        validate_int(depth_per_tick, "depth_per_tick", min_value=1)
        validate_finite_float(
            stress_spread_multiplier, "stress_spread_multiplier", min_value=0.0
        )
        validate_finite_float(
            regime_transition_probability,
            "regime_transition_probability",
            min_value=0.0,
            max_value=1.0,
        )

        self.random = random.Random(seed)

        self.mid_price = float(initial_price)
        self.tick_size = float(tick_size)
        self.base_spread = float(base_spread)
        self.volatility = float(volatility)
        self.regime = _normalize_regime(regime)

        self.shock_volatility_multiplier = float(shock_volatility_multiplier)
        self.shock_jump_probability = float(shock_jump_probability)
        self.shock_jump_scale = float(shock_jump_scale)
        self.informed_flow_probability = float(informed_flow_probability)
        self.informed_drift_scale = float(informed_drift_scale)
        self.sweeper_probability = float(sweeper_probability)
        self.sweeper_extra_levels = sweeper_extra_levels
        self.depth_per_tick = depth_per_tick
        self.stress_spread_multiplier = float(stress_spread_multiplier)
        self.regime_transition_probability = float(regime_transition_probability)

        self.timestamp = 0
        self.price_history = deque(maxlen=20)
        self.price_history.append(self.mid_price)

        self.last_price_change = 0.0
        self._last_bid_size = 50
        self._last_ask_size = 50
        self._stress_level = 0.0
        self._pending_informed_drift = 0.0
        self.last_order_type = "noise"

        self._ofi_window = ofi_window
        self._order_flow_history: deque[Tuple[int, int]] = deque(maxlen=ofi_window)
        self._ofi_signed_sum = 0
        self._ofi_total_sum = 0

    def set_regime(self, regime: Union[str, MarketRegime]) -> None:
        """Switch the active market regime."""
        self.regime = _normalize_regime(regime)

    def record_aggressive_order(self, side: Side, quantity: int) -> None:
        """Record an aggressive market order into the rolling signed OFI window."""
        if not isinstance(side, Side):
            raise ValueError("Invalid order side")
        validate_int(quantity, "Order quantity", min_value=1)

        signed_qty = quantity if side == Side.BUY else -quantity
        if len(self._order_flow_history) == self._ofi_window:
            old_signed, old_total = self._order_flow_history[0]
            self._ofi_signed_sum -= old_signed
            self._ofi_total_sum -= old_total

        self._order_flow_history.append((signed_qty, quantity))
        self._ofi_signed_sum += signed_qty
        self._ofi_total_sum += quantity

    def get_order_flow_imbalance(self) -> float:
        """Return rolling signed aggressive OFI in [-1.0, 1.0]."""
        if self._ofi_total_sum == 0:
            return 0.0
        return max(-1.0, min(1.0, self._ofi_signed_sum / self._ofi_total_sum))

    @staticmethod
    def get_book_imbalance(bid_size: float, ask_size: float) -> float:
        """Return L1 order-book depth imbalance in [-1.0, 1.0]."""
        total = bid_size + ask_size
        if total == 0:
            return 0.0
        return (bid_size - ask_size) / total

    def _align_to_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 8)

    def step(self) -> MarketState:
        """Generate one new market state."""
        if (
            self.regime_transition_probability > 0.0
            and self.random.random() < self.regime_transition_probability
        ):
            self.regime = self.random.choice(list(MarketRegime))

        params = _REGIME_PARAMS[self.regime]
        vol_mult = (
            self.shock_volatility_multiplier
            if self.regime == MarketRegime.VOLATILE_SHOCK
            else params["vol_mult"]
        )
        jump_prob = (
            self.shock_jump_probability
            if params["jump_prob"] is None
            else params["jump_prob"]
        )

        # 1. Generate market price movement (Gaussian + optional shock + latent drift)
        step_vol = self.volatility * vol_mult * (1.0 + 0.5 * self._stress_level)
        movement = self.random.gauss(0.0, step_vol)

        if jump_prob > 0.0 and self.random.random() < jump_prob:
            movement += self.random.gauss(0.0, self.shock_jump_scale)
            self._stress_level = min(3.0, self._stress_level + 1.5)

        if self._pending_informed_drift != 0.0:
            movement += self._pending_informed_drift
            self._pending_informed_drift = 0.0

        old_price = self.mid_price
        self.mid_price = max(self.tick_size, self.mid_price * (1.0 + movement))
        self.last_price_change = self.mid_price - old_price

        # 2. Calculate bid and ask prices with dynamic stress widening
        ofi = self.get_order_flow_imbalance()
        spread_mult = params["spread_mult"]
        if self._stress_level > 0.0 or (
            self.regime != MarketRegime.NORMAL and abs(ofi) > 0.0
        ):
            spread_mult += self.stress_spread_multiplier * (
                self._stress_level / 3.0
            ) + 0.5 * abs(ofi)

        half_spread = (self.base_spread * spread_mult) / 2.0
        best_bid = max(
            self.tick_size, self._align_to_tick(self.mid_price - half_spread)
        )
        best_ask = self._align_to_tick(self.mid_price + half_spread)

        if best_ask <= best_bid:
            best_ask = round(best_bid + self.tick_size, 8)

        # 3. Generate L1 market depth (thinned during post-sweep stress)
        if self.regime == MarketRegime.ADVERSARIAL_SWEEPER and self._stress_level > 0.5:
            bid_size = self.random.randint(5, 35)
            ask_size = self.random.randint(5, 35)
        else:
            bid_size = self.random.randint(10, 100)
            ask_size = self.random.randint(10, 100)

        self._last_bid_size = bid_size
        self._last_ask_size = ask_size

        # 4. Estimate recent realized volatility
        self.price_history.append(self.mid_price)
        prices = list(self.price_history)
        returns = [
            (prices[i] - prices[i - 1]) / prices[i - 1]
            for i in range(1, len(prices))
        ]

        if len(returns) > 1:
            mean_return = math.fsum(returns) / len(returns)
            variance = math.fsum(
                (value - mean_return) ** 2 for value in returns
            ) / len(returns)
            current_volatility = math.sqrt(variance)
        else:
            current_volatility = 0.0

        # 5. Decay latent stress and advance clock
        self._stress_level *= 0.75
        self.timestamp += 1

        return MarketState(
            timestamp=self.timestamp,
            best_bid=best_bid,
            best_ask=best_ask,
            last_trade_price=self._align_to_tick(self.mid_price),
            bid_size=bid_size,
            ask_size=ask_size,
            volatility=current_volatility,
            order_flow_imbalance=ofi,
            regime=self.regime.value,
        )

    def next_market_order(self) -> Tuple[Side, int]:
        """
        Generate an incoming aggressive market order and record it into OFI.

        BUY  -> incoming buyer may execute against our ask.
        SELL -> incoming seller may execute against our bid.
        """
        if (
            self.regime == MarketRegime.ADVERSARIAL_SWEEPER
            and self.random.random() < self.sweeper_probability
        ):
            side = Side.BUY if self.random.random() < 0.5 else Side.SELL
            touch_depth = (
                self._last_ask_size if side == Side.BUY else self._last_bid_size
            )
            extra_levels = self.random.randint(1, self.sweeper_extra_levels)
            quantity = (
                touch_depth
                + extra_levels * self.depth_per_tick
                + self.random.randint(1, 10)
            )
            direction = 1.0 if side == Side.BUY else -1.0
            self._pending_informed_drift += (
                direction * 0.5 * max(self.volatility, 0.001) * extra_levels
            )
            self._stress_level = min(3.0, self._stress_level + 1.0)
            self.last_order_type = "sweeper"

        elif (
            self.regime == MarketRegime.INFORMED_TOXIC
            and self.random.random() < self.informed_flow_probability
        ):
            # Private signal drives order now and realizes as price move next step
            direction = 1.0 if self.random.random() < 0.5 else -1.0
            side = Side.BUY if direction > 0 else Side.SELL
            quantity = self.random.randint(5, 20)
            self._pending_informed_drift += (
                direction
                * self.random.uniform(0.5, 1.5)
                * self.informed_drift_scale
            )
            self._stress_level = min(3.0, self._stress_level + 0.4)
            self.last_order_type = "informed"

        else:
            if self.last_price_change > 0:
                buy_probability = 0.60
            elif self.last_price_change < 0:
                buy_probability = 0.40
            else:
                buy_probability = 0.50

            side = (
                Side.BUY
                if self.random.random() < buy_probability
                else Side.SELL
            )
            max_qty = (
                15 if self.regime == MarketRegime.VOLATILE_SHOCK else 10
            )
            quantity = self.random.randint(1, max_qty)
            self.last_order_type = "noise"

        self.record_aggressive_order(side, quantity)
        return side, quantity

    def run(self, steps=100):
        """Generate multiple market states."""
        validate_int(steps, "steps", min_value=1)
        return [self.step() for _ in range(steps)]
