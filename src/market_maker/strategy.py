
from collections import deque
import math
from typing import Optional, Sequence, Tuple

from src.market_maker.models import (
    MarketState,
    Quote,
    Side,
    Trade,
    validate_finite_float,
    validate_int,
)


class MarketMakingStrategy:
    """
    Adaptive market-making strategy using:
    1. Microprice + OFI fair-value estimation
    2. Online EWMA realized volatility estimation
    3. Rolling signed OFI toxicity detection
    4. Post-fill markout tracking for adverse-selection defense (zero future leakage)
    5. Dynamic spread/size adaptation and inventory-aware reservation-price skew
    """

    def __init__(
        self,
        base_half_spread=0.02,
        volatility_multiplier=0.10,
        toxicity_multiplier=0.08,
        signal_multiplier=2.0,
        inventory_skew=0.01,
        base_quantity=10,
        max_inventory=100,
        tick_size=0.01,
        ewma_alpha=0.20,
        toxicity_window=10,
        toxicity_ewma_alpha=0.30,
        markout_horizon=5.0,
        markout_ewma_alpha=0.25,
        markout_multiplier=1.0,
        markout_decay_rate=0.25,
        normal_volatility_ref=0.0025,
        excess_volatility_multiplier=0.50,
        toxicity_threshold=0.25,
        vol_size_sensitivity=0.50,
        toxicity_size_sensitivity=1.0,
        markout_size_sensitivity=2.0,
        min_size_factor=0.20,
    ):
        validate_finite_float(
            base_half_spread, "base_half_spread", strictly_positive=True
        )
        validate_finite_float(tick_size, "tick_size", strictly_positive=True)
        validate_finite_float(
            volatility_multiplier, "volatility_multiplier", min_value=0.0
        )
        validate_finite_float(
            toxicity_multiplier, "toxicity_multiplier", min_value=0.0
        )
        validate_finite_float(
            signal_multiplier, "signal_multiplier", min_value=0.0
        )
        validate_finite_float(inventory_skew, "inventory_skew", min_value=0.0)
        validate_int(base_quantity, "base_quantity", min_value=1)
        validate_int(max_inventory, "max_inventory", min_value=1)
        validate_finite_float(
            ewma_alpha, "ewma_alpha", strictly_positive=True, max_value=1.0
        )
        validate_int(toxicity_window, "toxicity_window", min_value=1)
        validate_finite_float(
            toxicity_ewma_alpha,
            "toxicity_ewma_alpha",
            strictly_positive=True,
            max_value=1.0,
        )
        validate_finite_float(
            markout_horizon, "markout_horizon", strictly_positive=True
        )
        validate_finite_float(
            markout_ewma_alpha,
            "markout_ewma_alpha",
            strictly_positive=True,
            max_value=1.0,
        )
        validate_finite_float(
            markout_multiplier, "markout_multiplier", min_value=0.0
        )
        validate_finite_float(
            markout_decay_rate, "markout_decay_rate", min_value=0.0
        )
        validate_finite_float(
            normal_volatility_ref, "normal_volatility_ref", strictly_positive=True
        )
        validate_finite_float(
            excess_volatility_multiplier,
            "excess_volatility_multiplier",
            min_value=0.0,
        )
        validate_finite_float(
            toxicity_threshold, "toxicity_threshold", min_value=0.0, max_value=1.0
        )
        validate_finite_float(
            vol_size_sensitivity, "vol_size_sensitivity", min_value=0.0
        )
        validate_finite_float(
            toxicity_size_sensitivity, "toxicity_size_sensitivity", min_value=0.0
        )
        validate_finite_float(
            markout_size_sensitivity, "markout_size_sensitivity", min_value=0.0
        )
        validate_finite_float(
            min_size_factor,
            "min_size_factor",
            strictly_positive=True,
            max_value=1.0,
        )

        self.base_half_spread = float(base_half_spread)
        self.volatility_multiplier = float(volatility_multiplier)
        self.toxicity_multiplier = float(toxicity_multiplier)
        self.signal_multiplier = float(signal_multiplier)
        self.inventory_skew = float(inventory_skew)
        self.base_quantity = base_quantity
        self.max_inventory = max_inventory
        self.tick_size = float(tick_size)

        self.ewma_alpha = float(ewma_alpha)
        self.toxicity_window = toxicity_window
        self.toxicity_ewma_alpha = float(toxicity_ewma_alpha)
        self.markout_horizon = float(markout_horizon)
        self.markout_ewma_alpha = float(markout_ewma_alpha)
        self.markout_multiplier = float(markout_multiplier)
        self.markout_decay_rate = float(markout_decay_rate)
        self.normal_volatility_ref = float(normal_volatility_ref)
        self.excess_volatility_multiplier = float(excess_volatility_multiplier)
        self.toxicity_threshold = float(toxicity_threshold)
        self.vol_size_sensitivity = float(vol_size_sensitivity)
        self.toxicity_size_sensitivity = float(toxicity_size_sensitivity)
        self.markout_size_sensitivity = float(markout_size_sensitivity)
        self.min_size_factor = float(min_size_factor)

        # Online EWMA volatility state
        self.ewma_variance: Optional[float] = None
        self.ewma_volatility: float = 0.0
        self._last_mid_price: Optional[float] = None
        self._last_vol_timestamp: Optional[float] = None
        self._last_return: Optional[float] = None

        # Causal rolling relationship between previously observed OFI and
        # the price return realized on the same market update.
        self._flow_return_history: deque[Tuple[float, float]] = deque(maxlen=30)
        self.flow_predictability_score: float = 0.0

        # Rolling signed OFI toxicity state
        self._ofi_history: deque[float] = deque(maxlen=toxicity_window)
        self.ewma_signed_ofi: float = 0.0
        self.toxicity_score: float = 0.0
        self._last_tox_timestamp: Optional[float] = None

        # Post-fill markout state (strictly causal: evaluated only at t >= t_fill + horizon)
        self._pending_markouts: deque[dict] = deque()
        self.realized_markouts: deque[float] = deque(maxlen=200)
        self.ewma_markout: Optional[float] = None
        self.adverse_selection_score: float = 0.0
        self._last_markout_timestamp: Optional[float] = None

    def update_volatility(self, market: MarketState) -> float:
        """Update online EWMA volatility using current and past prices only."""
        if not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")

        if (
            self._last_vol_timestamp is not None
            and market.timestamp <= self._last_vol_timestamp
        ):
            return self.ewma_volatility

        if self._last_mid_price is not None and self._last_mid_price > 0:
            ret = (market.mid_price - self._last_mid_price) / self._last_mid_price
            self._last_return = ret
            ret_sq = ret * ret
            if self.ewma_variance is None:
                self.ewma_variance = ret_sq
            else:
                self.ewma_variance = (
                    self.ewma_alpha * ret_sq
                    + (1.0 - self.ewma_alpha) * self.ewma_variance
                )
            self.ewma_volatility = math.sqrt(self.ewma_variance)
        elif market.volatility > 0:
            self._last_return = 0.0
            self.ewma_volatility = market.volatility
            self.ewma_variance = market.volatility * market.volatility
        else:
            self._last_return = 0.0

        self._last_mid_price = market.mid_price
        self._last_vol_timestamp = market.timestamp
        return self.ewma_volatility

    def update_toxicity(self, market: MarketState) -> float:
        """Update rolling order-flow toxicity score from current signed OFI."""
        if not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")

        if (
            self._last_tox_timestamp is not None
            and market.timestamp <= self._last_tox_timestamp
        ):
            return self.toxicity_score

        ofi = market.order_flow_imbalance
        if self._last_return is not None:
            self._flow_return_history.append((ofi, self._last_return))
            if len(self._flow_return_history) >= 8:
                flow_values = [item[0] for item in self._flow_return_history]
                return_values = [item[1] for item in self._flow_return_history]
                mean_flow = sum(flow_values) / len(flow_values)
                mean_return = sum(return_values) / len(return_values)
                flow_var = sum((x - mean_flow) ** 2 for x in flow_values)
                return_var = sum((y - mean_return) ** 2 for y in return_values)
                if flow_var > 1e-15 and return_var > 1e-18:
                    covariance = sum(
                        (x - mean_flow) * (y - mean_return)
                        for x, y in self._flow_return_history
                    )
                    self.flow_predictability_score = max(
                        0.0,
                        min(1.0, covariance / math.sqrt(flow_var * return_var)),
                    )
                else:
                    self.flow_predictability_score = 0.0

        self._ofi_history.append(ofi)
        mean_ofi = sum(self._ofi_history) / len(self._ofi_history)
        self.ewma_signed_ofi = (
            self.toxicity_ewma_alpha * ofi
            + (1.0 - self.toxicity_ewma_alpha) * self.ewma_signed_ofi
        )
        persistent_pressure = 0.5 * abs(mean_ofi) + 0.5 * abs(ofi)
        self.toxicity_score = min(
            1.0, max(abs(self.ewma_signed_ofi), persistent_pressure)
        )
        self._last_tox_timestamp = market.timestamp
        return self.toxicity_score

    def record_trade(self, trade: Trade) -> None:
        """Register an executed fill for future causal markout evaluation."""
        if not isinstance(trade, Trade):
            raise ValueError("trade must be a Trade")
        self._pending_markouts.append(
            {
                "side": trade.side,
                "price": trade.price,
                "quantity": trade.quantity,
                "timestamp": trade.timestamp,
            }
        )

    def record_trades(self, trades: Sequence[Trade]) -> None:
        """Register multiple executed fills for causal markout evaluation."""
        for trade in trades:
            self.record_trade(trade)

    def update_markouts(self, market: MarketState) -> float:
        """
        Apply simulation-time exponential decay to stale markout signals and
        evaluate matured trades whose markout horizon has elapsed as of
        market.timestamp, without ever reading future prices.
        """
        if not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")

        # Apply causal time-based decay only when simulation timestamp advances
        if self._last_markout_timestamp is not None:
            dt = market.timestamp - self._last_markout_timestamp
            if dt > 0:
                decay_factor = math.exp(-self.markout_decay_rate * dt)
                if self.ewma_markout is not None:
                    self.ewma_markout *= decay_factor
                    self.adverse_selection_score = max(0.0, -self.ewma_markout)
                else:
                    self.adverse_selection_score *= decay_factor
                self._last_markout_timestamp = market.timestamp
        else:
            self._last_markout_timestamp = market.timestamp

        while (
            self._pending_markouts
            and market.timestamp
            >= self._pending_markouts[0]["timestamp"] + self.markout_horizon
        ):
            entry = self._pending_markouts.popleft()
            if entry["side"] == Side.BUY:
                markout = market.mid_price - entry["price"]
            else:
                markout = entry["price"] - market.mid_price

            self.realized_markouts.append(markout)
            if self.ewma_markout is None:
                self.ewma_markout = markout
            else:
                self.ewma_markout = (
                    self.markout_ewma_alpha * markout
                    + (1.0 - self.markout_ewma_alpha) * self.ewma_markout
                )
            self.adverse_selection_score = max(0.0, -self.ewma_markout)

        return self.ewma_markout if self.ewma_markout is not None else 0.0

    def _effective_volatility(self, market: MarketState) -> float:
        return max(market.volatility, self.ewma_volatility)

    def _effective_toxicity(self, market: MarketState) -> float:
        # Preserve the existing defensive response when predictive evidence
        # is weak. Only amplify toxicity when rolling OFI/return correlation
        # provides causal evidence that aggressive flow predicts price moves.
        evidence_factor = min(1.5, 1.0 + 10.0 * self.flow_predictability_score)
        raw_toxicity = max(abs(market.order_flow_imbalance), self.toxicity_score)
        return min(1.0, raw_toxicity * evidence_factor)

    def calculate_fair_value(self, market: MarketState) -> float:
        """
        Estimate fair value using microprice and signed order-flow imbalance.
        """
        if not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")

        total_size = market.bid_size + market.ask_size

        if total_size == 0:
            microprice = market.mid_price
        else:
            microprice = (
                market.best_ask * market.bid_size
                + market.best_bid * market.ask_size
            ) / total_size

        signal_adjustment = (
            market.order_flow_imbalance
            * self.tick_size
            * self.signal_multiplier
        )

        return microprice + signal_adjustment

    def calculate_spread(self, market: MarketState) -> float:
        """
        Calculate adaptive half-spread: competitive near touch in normal regimes,
        widening with EWMA/realized volatility, OFI toxicity, and adverse markouts.
        """
        if not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")

        eff_vol = self._effective_volatility(market)
        eff_tox = self._effective_toxicity(market)

        base_vol_premium = (
            market.mid_price * eff_vol * self.volatility_multiplier
        )
        excess_vol = max(0.0, eff_vol - self.normal_volatility_ref)
        stress_vol_premium = (
            market.mid_price * excess_vol * self.excess_volatility_multiplier
        )
        toxicity_premium = eff_tox * self.toxicity_multiplier
        adverse_premium = self.adverse_selection_score * self.markout_multiplier

        half_spread = (
            self.base_half_spread
            + base_vol_premium
            + stress_vol_premium
            + toxicity_premium
            + adverse_premium
        )

        return max(half_spread, self.tick_size)

    def calculate_inventory_skew(self, inventory: int) -> float:
        """
        Shift both quotes to manage inventory exposure (reservation price skew).

        Positive inventory -> shift quotes down.
        Negative inventory -> shift quotes up.
        """
        validate_int(inventory, "Inventory")
        return inventory * self.inventory_skew

    def calculate_quote_quantities(
        self,
        inventory: int,
        market: Optional[MarketState] = None,
    ) -> Tuple[int, int]:
        """
        Adapt quote size by stress (volatility, toxicity, adverse markouts)
        and asymmetrically throttle the inventory-increasing side.
        """
        validate_int(inventory, "Inventory")
        if market is not None and not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")

        eff_vol = (
            self._effective_volatility(market)
            if market is not None
            else self.ewma_volatility
        )
        eff_tox = (
            self._effective_toxicity(market)
            if market is not None
            else self.toxicity_score
        )

        excess_vol_ratio = max(
            0.0, (eff_vol - self.normal_volatility_ref) / self.normal_volatility_ref
        )
        excess_tox = max(0.0, eff_tox - self.toxicity_threshold)
        stress_penalty = (
            self.vol_size_sensitivity * excess_vol_ratio
            + self.toxicity_size_sensitivity * excess_tox
            + self.markout_size_sensitivity * self.adverse_selection_score
        )
        size_factor = max(self.min_size_factor, 1.0 / (1.0 + stress_penalty))
        scaled_base = max(1, round(self.base_quantity * size_factor))

        inventory_ratio = min(abs(inventory) / self.max_inventory, 1.0)

        if inventory > 0:
            bid_quantity = max(
                1, round(scaled_base * (1.0 - inventory_ratio))
            )
            ask_quantity = scaled_base
        elif inventory < 0:
            bid_quantity = scaled_base
            ask_quantity = max(
                1, round(scaled_base * (1.0 - inventory_ratio))
            )
        else:
            bid_quantity = scaled_base
            ask_quantity = scaled_base

        return bid_quantity, ask_quantity

    def generate_quote(
        self,
        market: MarketState,
        inventory: int = 0,
        trades: Optional[Sequence[Trade]] = None,
    ) -> Quote:
        """
        Update causal estimators and generate positive, tick-aligned bid/ask quotes.
        """
        if not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")
        validate_int(inventory, "Inventory")

        # Update strictly causal estimators using only information up to market.timestamp
        self.update_volatility(market)
        self.update_toxicity(market)
        self.update_markouts(market)
        if trades:
            self.record_trades(trades)

        fair_value = self.calculate_fair_value(market)
        half_spread = self.calculate_spread(market)
        inventory_skew = self.calculate_inventory_skew(inventory)

        bid_price = fair_value - half_spread - inventory_skew
        ask_price = fair_value + half_spread - inventory_skew

        # Align prices to tick size and enforce positive, non-crossed bounds
        bid_price = max(
            self.tick_size,
            round(round(bid_price / self.tick_size) * self.tick_size, 8),
        )
        ask_price = max(
            bid_price + self.tick_size,
            round(round(ask_price / self.tick_size) * self.tick_size, 8),
        )

        if bid_price >= ask_price:
            ask_price = round(bid_price + self.tick_size, 8)

        bid_quantity, ask_quantity = self.calculate_quote_quantities(
            inventory, market=market
        )

        return Quote(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_quantity=bid_quantity,
            ask_quantity=ask_quantity,
        )
