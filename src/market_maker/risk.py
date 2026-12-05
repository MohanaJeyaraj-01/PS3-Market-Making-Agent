
from typing import Optional

from src.market_maker.models import (
    MarketState,
    Side,
    validate_finite_float,
    validate_int,
)


class RiskManager:
    """
    Controls order quantities, prevents inventory limit violations, and enforces
    a drawdown circuit breaker with safe risk-reducing unwind behavior.
    """

    def __init__(
        self,
        max_inventory: int = 100,
        max_order_size: int = 10,
        max_price_deviation_pct: Optional[float] = None,
        max_drawdown: Optional[float] = None,
        cooldown_steps: int = 0,
    ):
        validate_int(max_inventory, "max_inventory", min_value=1)
        validate_int(max_order_size, "max_order_size", min_value=1)
        if max_price_deviation_pct is not None:
            validate_finite_float(
                max_price_deviation_pct,
                "max_price_deviation_pct",
                strictly_positive=True,
                max_value=1.0,
            )
        if max_drawdown is not None:
            validate_finite_float(
                max_drawdown, "max_drawdown", strictly_positive=True
            )
        validate_int(cooldown_steps, "cooldown_steps", min_value=0)

        self.max_inventory = max_inventory
        self.max_order_size = max_order_size
        self.max_price_deviation_pct = max_price_deviation_pct
        self.max_drawdown = (
            float(max_drawdown) if max_drawdown is not None else None
        )
        self.cooldown_steps = cooldown_steps

        self.risk_off: bool = False
        self.circuit_breaker_trips: int = 0
        self.current_drawdown: float = 0.0
        self._cooldown_remaining: int = 0

    def update_drawdown(
        self, drawdown: float, inventory: Optional[int] = None
    ) -> bool:
        """
        Update current drawdown and manage circuit-breaker state.

        When max_drawdown is breached, enters risk-off mode. Recovery occurs
        only via explicit reset (when cooldown_steps == 0) or after
        cooldown_steps consecutive safe updates below max_drawdown.
        """
        dd = validate_finite_float(drawdown, "drawdown", min_value=0.0)
        if inventory is not None:
            validate_int(inventory, "Inventory")

        self.current_drawdown = dd

        if self.max_drawdown is not None and dd >= self.max_drawdown:
            if not self.risk_off:
                self.circuit_breaker_trips += 1
            self.risk_off = True
            self._cooldown_remaining = self.cooldown_steps
            return self.risk_off

        if self.risk_off and self.cooldown_steps > 0:
            inventory_safe = (
                inventory is None or abs(inventory) <= self.max_inventory
            )
            if inventory_safe:
                self._cooldown_remaining = max(0, self._cooldown_remaining - 1)
                if self._cooldown_remaining == 0:
                    self.risk_off = False

        return self.risk_off

    def reset_circuit_breaker(self, current_drawdown: float = 0.0) -> None:
        """Explicitly clear risk-off mode if drawdown is below threshold."""
        dd = validate_finite_float(
            current_drawdown, "current_drawdown", min_value=0.0
        )
        if self.max_drawdown is not None and dd >= self.max_drawdown:
            raise ValueError(
                "Cannot reset circuit breaker while drawdown exceeds threshold"
            )
        self.current_drawdown = dd
        self.risk_off = False
        self._cooldown_remaining = 0

    def validate_order(
        self,
        side: Side,
        quantity: int,
        inventory: int,
        pending_buy: int = 0,
        pending_sell: int = 0,
    ) -> int:
        """
        Return the permitted order quantity.

        Risk-reducing orders remain permitted even during inventory breaches
        or risk-off circuit-breaker mode, while capped so they do not flip
        across zero during risk-off unwinding.
        """
        if not isinstance(side, Side):
            raise ValueError("Invalid order side")

        validate_int(quantity, "Order quantity", min_value=1)
        validate_int(inventory, "Inventory")
        validate_int(pending_buy, "Pending buy", min_value=0)
        validate_int(pending_sell, "Pending sell", min_value=0)

        requested = min(quantity, self.max_order_size)

        if self.risk_off:
            if inventory > 0 and side == Side.SELL:
                return max(0, min(requested, inventory - pending_sell))
            if inventory < 0 and side == Side.BUY:
                return max(0, min(requested, (-inventory) - pending_buy))
            return 0

        if side == Side.BUY:
            capacity = self.max_inventory - inventory - pending_buy
        else:
            capacity = self.max_inventory + inventory - pending_sell

        return max(0, min(requested, capacity))

    def validate_price(
        self,
        price: float,
        market: Optional[MarketState] = None,
    ) -> bool:
        """Check that an order price is finite, positive, and within collar."""
        validate_finite_float(price, "Order price", strictly_positive=True)
        if market is None or self.max_price_deviation_pct is None:
            return True
        if not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")
        deviation = abs(price - market.mid_price) / market.mid_price
        return deviation <= self.max_price_deviation_pct

    def check_inventory(self, inventory: int) -> bool:
        """Check whether current inventory is within limits."""
        validate_int(inventory, "Inventory")
        return abs(inventory) <= self.max_inventory
