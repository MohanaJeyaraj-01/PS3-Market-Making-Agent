
from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional


def validate_int(
    value,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Validate that a value is a strict integer (not bool) within bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return value


def validate_finite_float(
    value,
    name: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strictly_positive: bool = False,
) -> float:
    """Validate that a value is a finite real number (not bool) within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and numeric <= 0:
        raise ValueError(f"{name} must be positive")
    if min_value is not None and numeric < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and numeric > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return numeric


def validate_non_empty_str(value, name: str) -> str:
    """Validate that a value is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


class Side(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(Enum):
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class MarketRegime(Enum):
    NORMAL = "normal"
    VOLATILE_SHOCK = "volatile_shock"
    INFORMED_TOXIC = "informed_toxic"
    ADVERSARIAL_SWEEPER = "adversarial_sweeper"


@dataclass
class MarketState:
    timestamp: float
    best_bid: float
    best_ask: float
    last_trade_price: float
    bid_size: float
    ask_size: float
    volatility: float = 0.0
    order_flow_imbalance: float = 0.0
    regime: str = MarketRegime.NORMAL.value

    def __post_init__(self):
        validate_finite_float(self.timestamp, "Timestamp", min_value=0.0)
        validate_finite_float(self.best_bid, "Best bid", strictly_positive=True)
        validate_finite_float(self.best_ask, "Best ask", strictly_positive=True)

        if self.best_bid >= self.best_ask:
            raise ValueError("Best bid must be lower than best ask")

        validate_finite_float(
            self.last_trade_price, "Last trade price", strictly_positive=True
        )
        validate_finite_float(self.bid_size, "Bid size", min_value=0.0)
        validate_finite_float(self.ask_size, "Ask size", min_value=0.0)
        validate_finite_float(self.volatility, "Volatility", min_value=0.0)
        validate_finite_float(
            self.order_flow_imbalance,
            "Order flow imbalance",
            min_value=-1.0,
            max_value=1.0,
        )
        validate_non_empty_str(self.regime, "Regime")

    @property
    def mid_price(self) -> float:
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid

    @property
    def book_imbalance(self) -> float:
        """L1 order-book depth imbalance in [-1, 1], distinct from signed OFI."""
        total = self.bid_size + self.ask_size
        if total == 0:
            return 0.0
        return (self.bid_size - self.ask_size) / total


@dataclass
class Quote:
    bid_price: float
    ask_price: float
    bid_quantity: int
    ask_quantity: int

    def __post_init__(self):
        validate_finite_float(self.bid_price, "Bid price", strictly_positive=True)
        validate_finite_float(self.ask_price, "Ask price", strictly_positive=True)

        if self.bid_price >= self.ask_price:
            raise ValueError("Quote bid must be lower than quote ask")

        validate_int(self.bid_quantity, "Bid quantity", min_value=1)
        validate_int(self.ask_quantity, "Ask quantity", min_value=1)


@dataclass
class Trade:
    order_id: str
    side: Side
    price: float
    quantity: int
    timestamp: float
    fee: float = 0.0
    is_maker: bool = True

    def __post_init__(self):
        validate_non_empty_str(self.order_id, "Order ID")
        if not isinstance(self.side, Side):
            raise ValueError("Invalid trade side")
        validate_finite_float(self.price, "Trade price", strictly_positive=True)
        validate_int(self.quantity, "Trade quantity", min_value=1)
        validate_finite_float(self.timestamp, "Trade timestamp", min_value=0.0)
        validate_finite_float(self.fee, "Trade fee")
        if not isinstance(self.is_maker, bool):
            raise ValueError("is_maker must be a boolean")


@dataclass
class Order:
    order_id: str
    side: Side
    price: float
    quantity: int
    timestamp: float
    filled_quantity: int = 0
    status: Optional[OrderStatus] = None
    client_order_id: Optional[str] = None
    sequence: int = 0
    queue_ahead: int = 0

    @property
    def remaining_quantity(self) -> int:
        return self.quantity - self.filled_quantity

    def __post_init__(self):
        validate_non_empty_str(self.order_id, "Order ID")
        if not isinstance(self.side, Side):
            raise ValueError("Invalid order side")
        validate_finite_float(self.price, "Order price", strictly_positive=True)
        validate_int(self.quantity, "Order quantity", min_value=1)
        validate_finite_float(self.timestamp, "Order timestamp", min_value=0.0)
        validate_int(
            self.filled_quantity,
            "Filled quantity",
            min_value=0,
            max_value=self.quantity,
        )
        validate_int(self.sequence, "Order sequence", min_value=0)
        validate_int(self.queue_ahead, "Queue ahead", min_value=0)

        if self.status is None:
            if self.filled_quantity == self.quantity:
                self.status = OrderStatus.FILLED
            elif self.filled_quantity > 0:
                self.status = OrderStatus.PARTIALLY_FILLED
            else:
                self.status = OrderStatus.OPEN

        if not isinstance(self.status, OrderStatus):
            raise ValueError("Invalid order status")

        if self.client_order_id is not None:
            validate_non_empty_str(self.client_order_id, "Client order ID")

        if self.status == OrderStatus.FILLED and self.remaining_quantity != 0:
            raise ValueError("Filled order must have zero remaining quantity")
        if self.status == OrderStatus.OPEN and self.filled_quantity != 0:
            raise ValueError("Open order cannot have non-zero filled quantity")
        if (
            self.status == OrderStatus.PARTIALLY_FILLED
            and not (0 < self.filled_quantity < self.quantity)
        ):
            raise ValueError(
                "Partially filled order must have 0 < filled_quantity < quantity"
            )
        if self.status == OrderStatus.REJECTED and self.filled_quantity != 0:
            raise ValueError("Rejected order cannot have filled quantity")
