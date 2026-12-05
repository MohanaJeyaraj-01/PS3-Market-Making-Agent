
from decimal import Decimal
import threading
from typing import List, Optional, Tuple

from src.market_maker.models import (
    MarketState,
    Order,
    OrderStatus,
    Quote,
    Side,
    Trade,
    validate_finite_float,
    validate_int,
    validate_non_empty_str,
)
from src.market_maker.risk import RiskManager


class ExecutionEngine:
    """
    Thread-safe execution engine managing active quotes, price-time priority
    matching, market depth consumption, partial fills, fees, inventory, and cash.

    Incoming BUY  -> executes against our SELL order.
    Incoming SELL -> executes against our BUY order.
    """

    def __init__(
        self,
        risk_manager: Optional[RiskManager] = None,
        maker_fee_rate: float = 0.0,
        taker_fee_rate: float = 0.0,
        tick_size: float = 0.01,
        depth_per_tick: int = 20,
        queue_ahead_fraction: float = 1.0,
    ):
        if risk_manager is not None and not isinstance(risk_manager, RiskManager):
            raise ValueError("risk_manager must be a RiskManager instance")

        validate_finite_float(
            maker_fee_rate, "maker_fee_rate", min_value=-0.05, max_value=0.1
        )
        validate_finite_float(
            taker_fee_rate, "taker_fee_rate", min_value=0.0, max_value=0.1
        )
        validate_finite_float(tick_size, "tick_size", strictly_positive=True)
        validate_int(depth_per_tick, "depth_per_tick", min_value=0)
        validate_finite_float(
            queue_ahead_fraction, "queue_ahead_fraction", min_value=0.0, max_value=1.0
        )

        self.risk = risk_manager or RiskManager()
        self.maker_fee_rate = float(maker_fee_rate)
        self.taker_fee_rate = float(taker_fee_rate)
        self.tick_size = float(tick_size)
        self.depth_per_tick = depth_per_tick
        self.queue_ahead_fraction = float(queue_ahead_fraction)

        self._lock = threading.RLock()
        self.inventory = 0
        self._cash_decimal = Decimal("0")
        self._total_fees_decimal = Decimal("0")

        self.active_orders: dict[str, Order] = {}
        self.order_history: List[Order] = []
        self.trades: List[Trade] = []

        self.order_counter = 0
        self.total_submitted_quantity = 0
        self.maker_volume = 0
        self.taker_volume = 0
        self.suppressed_duplicates = 0
        self.rejected_orders = 0

        self._last_timestamp = 0.0
        self._seen_idempotency_keys: set[str] = set()
        self._seen_client_order_ids: set[str] = set()
        self._seen_event_ids: set[str] = set()

    @property
    def cash(self) -> float:
        return float(self._cash_decimal)

    @cash.setter
    def cash(self, value: float) -> None:
        numeric = validate_finite_float(value, "cash")
        self._cash_decimal = Decimal(str(numeric))

    @property
    def total_fees(self) -> float:
        return float(self._total_fees_decimal)

    def _next_order_id(self) -> Tuple[str, int]:
        self.order_counter += 1
        return f"ORD-{self.order_counter}", self.order_counter

    def _validate_and_advance_timestamp(self, timestamp: float) -> float:
        ts = validate_finite_float(timestamp, "Timestamp", min_value=0.0)
        if ts < self._last_timestamp:
            raise ValueError(
                f"Timestamp {ts} cannot be earlier than last timestamp {self._last_timestamp}"
            )
        self._last_timestamp = ts
        return ts

    def _initial_queue_ahead(
        self, side: Side, price: float, market: Optional[MarketState]
    ) -> int:
        if market is None:
            return 0
        touch_price = market.best_bid if side == Side.BUY else market.best_ask
        touch_depth = int(market.bid_size if side == Side.BUY else market.ask_size)
        ticks_behind = (
            round((touch_price - price) / self.tick_size)
            if side == Side.BUY
            else round((price - touch_price) / self.tick_size)
        )
        if ticks_behind < 0:
            return 0
        if ticks_behind == 0:
            return int(round(touch_depth * self.queue_ahead_fraction))
        return touch_depth + ticks_behind * self.depth_per_tick

    def _record_fill(
        self,
        order_id: str,
        side: Side,
        price: float,
        quantity: int,
        timestamp: float,
        is_maker: bool,
    ) -> Trade:
        rate = self.maker_fee_rate if is_maker else self.taker_fee_rate
        notional = Decimal(str(price)) * Decimal(quantity)
        fee_dec = notional * Decimal(str(rate))

        if side == Side.BUY:
            self.inventory += quantity
            self._cash_decimal -= notional + fee_dec
        else:
            self.inventory -= quantity
            self._cash_decimal += notional - fee_dec

        self._total_fees_decimal += fee_dec
        if is_maker:
            self.maker_volume += quantity
        else:
            self.taker_volume += quantity

        trade = Trade(
            order_id=order_id,
            side=side,
            price=price,
            quantity=quantity,
            timestamp=timestamp,
            fee=float(fee_dec),
            is_maker=is_maker,
        )
        self.trades.append(trade)
        return trade

    def _reject_order(
        self,
        side: Side,
        price: float,
        quantity: int,
        timestamp: float,
        client_order_id: Optional[str] = None,
    ) -> Order:
        order_id, seq = self._next_order_id()
        order = Order(
            order_id=order_id,
            side=side,
            price=price,
            quantity=quantity,
            timestamp=timestamp,
            status=OrderStatus.REJECTED,
            client_order_id=client_order_id,
            sequence=seq,
        )
        self.order_history.append(order)
        self.rejected_orders += 1
        return order

    def _is_unchanged_quote(
        self,
        quote: Quote,
        buy_quantity: int,
        sell_quantity: int,
        market: Optional[MarketState],
    ) -> bool:
        if market is not None and (
            quote.bid_price >= market.best_ask or quote.ask_price <= market.best_bid
        ):
            return False

        active_buys = [o for o in self.active_orders.values() if o.side == Side.BUY]
        active_sells = [o for o in self.active_orders.values() if o.side == Side.SELL]

        expected_buys = 1 if buy_quantity > 0 else 0
        expected_sells = 1 if sell_quantity > 0 else 0
        if len(active_buys) != expected_buys or len(active_sells) != expected_sells:
            return False

        if expected_buys:
            b = active_buys[0]
            if (
                b.status != OrderStatus.OPEN
                or b.price != quote.bid_price
                or b.quantity != buy_quantity
            ):
                return False

        if expected_sells:
            s = active_sells[0]
            if (
                s.status != OrderStatus.OPEN
                or s.price != quote.ask_price
                or s.quantity != sell_quantity
            ):
                return False

        return True

    def _place_side_order(
        self,
        side: Side,
        price: float,
        quantity: int,
        timestamp: float,
        market: Optional[MarketState],
        client_order_id: Optional[str] = None,
    ) -> Tuple[Optional[Order], List[Trade]]:
        if quantity <= 0:
            return None, []

        if not self.risk.validate_price(price, market):
            return self._reject_order(side, price, quantity, timestamp, client_order_id), []

        order_id, seq = self._next_order_id()
        executed_trades: List[Trade] = []
        remaining_to_rest = quantity
        filled_now = 0

        # Immediate crossing (taker) fill if quote crosses market touch
        if market is not None:
            crosses = (
                (side == Side.BUY and price >= market.best_ask)
                or (side == Side.SELL and price <= market.best_bid)
            )
            if crosses:
                cross_price = market.best_ask if side == Side.BUY else market.best_bid
                available_depth = int(
                    market.ask_size if side == Side.BUY else market.bid_size
                )
                taker_fill = min(remaining_to_rest, available_depth)
                if taker_fill > 0:
                    executed_trades.append(
                        self._record_fill(
                            order_id=order_id,
                            side=side,
                            price=cross_price,
                            quantity=taker_fill,
                            timestamp=timestamp,
                            is_maker=False,
                        )
                    )
                    filled_now += taker_fill
                    remaining_to_rest -= taker_fill

        status = (
            OrderStatus.FILLED
            if remaining_to_rest == 0
            else (
                OrderStatus.PARTIALLY_FILLED
                if filled_now > 0
                else OrderStatus.OPEN
            )
        )
        queue_ahead = (
            self._initial_queue_ahead(side, price, market)
            if remaining_to_rest > 0
            else 0
        )

        order = Order(
            order_id=order_id,
            side=side,
            price=price,
            quantity=quantity,
            timestamp=timestamp,
            filled_quantity=filled_now,
            status=status,
            client_order_id=client_order_id,
            sequence=seq,
            queue_ahead=queue_ahead,
        )
        self.order_history.append(order)
        self.total_submitted_quantity += quantity
        if client_order_id is not None:
            self._seen_client_order_ids.add(client_order_id)

        if order.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED):
            self.active_orders[order.order_id] = order

        return order, executed_trades

    def cancel_all_orders(self) -> None:
        """Cancel all currently active orders."""
        with self._lock:
            for order in self.active_orders.values():
                if order.status in (
                    OrderStatus.OPEN,
                    OrderStatus.PARTIALLY_FILLED,
                ):
                    order.status = OrderStatus.CANCELLED
            self.active_orders.clear()

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a single active order by order ID."""
        validate_non_empty_str(order_id, "order_id")
        with self._lock:
            order = self.active_orders.pop(order_id, None)
            if order is None:
                return False
            if order.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED):
                order.status = OrderStatus.CANCELLED
            return True

    def submit_order(
        self,
        side: Side,
        price: float,
        quantity: int,
        timestamp: float,
        client_order_id: Optional[str] = None,
        market: Optional[MarketState] = None,
    ) -> Optional[Order]:
        """
        Submit an individual limit order without cancelling existing quotes.
        Enforces duplicate client_order_id suppression and pending risk limits.
        """
        if not isinstance(side, Side):
            raise ValueError("Invalid order side")
        validate_finite_float(price, "Order price", strictly_positive=True)
        validate_int(quantity, "Order quantity", min_value=1)
        if client_order_id is not None:
            validate_non_empty_str(client_order_id, "client_order_id")
        if market is not None and not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")

        with self._lock:
            ts = self._validate_and_advance_timestamp(timestamp)

            if (
                client_order_id is not None
                and client_order_id in self._seen_client_order_ids
            ):
                self.suppressed_duplicates += 1
                return None

            pending_buy, pending_sell = self.get_pending_quantities()
            allowed_qty = self.risk.validate_order(
                side,
                quantity,
                self.inventory,
                pending_buy=pending_buy,
                pending_sell=pending_sell,
            )

            if allowed_qty == 0:
                if client_order_id is not None:
                    self._seen_client_order_ids.add(client_order_id)
                return self._reject_order(side, price, quantity, ts, client_order_id)

            order, _ = self._place_side_order(
                side=side,
                price=price,
                quantity=allowed_qty,
                timestamp=ts,
                market=market,
                client_order_id=client_order_id,
            )
            return order

    def place_quotes(
        self,
        quote: Quote,
        timestamp: float,
        market: Optional[MarketState] = None,
        idempotency_key: Optional[str] = None,
        skip_unchanged: bool = False,
    ) -> List[Trade]:
        """
        Cancel old quotes (unless unchanged when skip_unchanged=True) and place
        new risk-checked quotes. Returns any immediate crossing (taker) trades.
        """
        if not isinstance(quote, Quote):
            raise ValueError("quote must be a Quote")
        if market is not None and not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")
        if idempotency_key is not None:
            validate_non_empty_str(idempotency_key, "idempotency_key")

        with self._lock:
            ts = self._validate_and_advance_timestamp(timestamp)

            if (
                idempotency_key is not None
                and idempotency_key in self._seen_idempotency_keys
            ):
                self.suppressed_duplicates += 1
                return []

            buy_quantity = self.risk.validate_order(
                Side.BUY,
                quote.bid_quantity,
                self.inventory,
            )
            sell_quantity = self.risk.validate_order(
                Side.SELL,
                quote.ask_quantity,
                self.inventory,
            )

            if skip_unchanged and self._is_unchanged_quote(
                quote, buy_quantity, sell_quantity, market
            ):
                if idempotency_key is not None:
                    self._seen_idempotency_keys.add(idempotency_key)
                return []

            self.cancel_all_orders()

            immediate_trades: List[Trade] = []
            _, buy_trades = self._place_side_order(
                Side.BUY, quote.bid_price, buy_quantity, ts, market
            )
            immediate_trades.extend(buy_trades)

            # Re-validate sell against updated inventory if buy crossed immediately
            if buy_trades:
                sell_quantity = self.risk.validate_order(
                    Side.SELL,
                    quote.ask_quantity,
                    self.inventory,
                )

            _, sell_trades = self._place_side_order(
                Side.SELL, quote.ask_price, sell_quantity, ts, market
            )
            immediate_trades.extend(sell_trades)

            if idempotency_key is not None:
                self._seen_idempotency_keys.add(idempotency_key)

            return immediate_trades

    def _enforce_risk_off_orders(self) -> None:
        """Cancel stale risk-increasing orders and cap unwind orders to inventory.

        Orders may have been submitted before the drawdown breaker activated.
        Revalidate the live book before allowing another aggressive order to fill,
        so stale quotes cannot increase exposure or flip inventory through zero.
        """
        if not self.risk.risk_off:
            return

        with self._lock:
            if self.inventory == 0:
                self.cancel_all_orders()
                return

            unwind_side = Side.SELL if self.inventory > 0 else Side.BUY
            remaining_unwind = abs(self.inventory)

            for order in sorted(
                list(self.active_orders.values()),
                key=lambda item: (item.timestamp, item.sequence),
            ):
                if order.side != unwind_side or remaining_unwind <= 0:
                    order.status = OrderStatus.CANCELLED
                    self.active_orders.pop(order.order_id, None)
                    continue

                allowed_remaining = min(
                    order.remaining_quantity, remaining_unwind
                )
                order.quantity = order.filled_quantity + allowed_remaining
                remaining_unwind -= allowed_remaining

                if allowed_remaining <= 0:
                    order.status = OrderStatus.CANCELLED
                    self.active_orders.pop(order.order_id, None)

    def process_market_order(
        self,
        incoming_side: Side,
        incoming_quantity: int,
        timestamp: float,
        market: Optional[MarketState] = None,
        event_id: Optional[str] = None,
    ) -> List[Trade]:
        """
        Simulate an incoming aggressive market order hitting our resting quotes
        in strict price-time priority. When market is provided, consumes
        external book depth and respects queue priority.
        """
        if not isinstance(incoming_side, Side):
            raise ValueError("Invalid incoming order side")
        validate_int(incoming_quantity, "Incoming quantity", min_value=1)
        if market is not None and not isinstance(market, MarketState):
            raise ValueError("market must be a MarketState")
        if event_id is not None:
            validate_non_empty_str(event_id, "event_id")

        with self._lock:
            ts = self._validate_and_advance_timestamp(timestamp)
            self._enforce_risk_off_orders()

            if event_id is not None and event_id in self._seen_event_ids:
                self.suppressed_duplicates += 1
                return []

            our_side = Side.SELL if incoming_side == Side.BUY else Side.BUY

            matching_orders = [
                order
                for order in self.active_orders.values()
                if order.side == our_side
                and order.status
                in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED)
            ]

            if our_side == Side.SELL:
                matching_orders.sort(
                    key=lambda o: (o.price, o.timestamp, o.sequence)
                )
            else:
                matching_orders.sort(
                    key=lambda o: (-o.price, o.timestamp, o.sequence)
                )

            remaining = incoming_quantity
            external_consumed = 0
            executed_trades: List[Trade] = []

            for order in matching_orders:
                if remaining <= 0:
                    break

                if market is not None and order.queue_ahead > 0:
                    needed_ahead = max(0, order.queue_ahead - external_consumed)
                    if needed_ahead > 0:
                        absorbed = min(remaining, needed_ahead)
                        order.queue_ahead -= absorbed
                        external_consumed += absorbed
                        remaining -= absorbed
                        if remaining <= 0:
                            break

                fill_quantity = min(remaining, order.remaining_quantity)
                if fill_quantity <= 0:
                    continue

                order.filled_quantity += fill_quantity
                if order.remaining_quantity == 0:
                    order.status = OrderStatus.FILLED
                    self.active_orders.pop(order.order_id, None)
                else:
                    order.status = OrderStatus.PARTIALLY_FILLED

                trade = self._record_fill(
                    order_id=order.order_id,
                    side=order.side,
                    price=order.price,
                    quantity=fill_quantity,
                    timestamp=ts,
                    is_maker=True,
                )
                executed_trades.append(trade)
                remaining -= fill_quantity

            if event_id is not None:
                self._seen_event_ids.add(event_id)

            return executed_trades

    def get_unrealized_pnl(self, market_price: float) -> float:
        """Calculate mark-to-market P&L."""
        price = validate_finite_float(
            market_price, "Market price", strictly_positive=True
        )
        with self._lock:
            return float(self._cash_decimal + Decimal(self.inventory) * Decimal(str(price)))

    def get_pending_quantities(self) -> Tuple[int, int]:
        """Return outstanding BUY and SELL quantities."""
        with self._lock:
            pending_buy = sum(
                order.remaining_quantity
                for order in self.active_orders.values()
                if order.side == Side.BUY
            )
            pending_sell = sum(
                order.remaining_quantity
                for order in self.active_orders.values()
                if order.side == Side.SELL
            )
            return pending_buy, pending_sell

    def get_snapshot(self) -> dict:
        """Return a thread-safe snapshot of current execution state."""
        with self._lock:
            pending_buy, pending_sell = self.get_pending_quantities()
            return {
                "inventory": self.inventory,
                "cash": self.cash,
                "total_fees": self.total_fees,
                "active_order_count": len(self.active_orders),
                "pending_buy": pending_buy,
                "pending_sell": pending_sell,
                "trade_count": len(self.trades),
                "maker_volume": self.maker_volume,
                "taker_volume": self.taker_volume,
                "suppressed_duplicates": self.suppressed_duplicates,
                "rejected_orders": self.rejected_orders,
            }
