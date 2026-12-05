
from typing import Optional

from .simulator import MarketSimulator
from .strategy import MarketMakingStrategy
from .risk import RiskManager
from .execution import ExecutionEngine
from .metrics import PerformanceTracker
from .models import validate_finite_float, validate_int


def run_simulation(
    steps=500,
    seed=42,
    maker_fee_rate: float = 0.0002,
    taker_fee_rate: float = 0.0005,
    skip_unchanged: bool = True,
    max_inventory: int = 100,
    max_order_size: int = 10,
    max_drawdown: Optional[float] = 100.0,
    cooldown_steps: int = 20,
    regime: str = "normal",
):
    validate_int(steps, "steps", min_value=1)
    validate_int(max_inventory, "max_inventory", min_value=1)
    validate_int(max_order_size, "max_order_size", min_value=1)
    validate_int(cooldown_steps, "cooldown_steps", min_value=0)
    validate_finite_float(
        maker_fee_rate, "maker_fee_rate", min_value=-0.05, max_value=0.1
    )
    validate_finite_float(
        taker_fee_rate, "taker_fee_rate", min_value=0.0, max_value=0.1
    )
    if max_drawdown is not None:
        validate_finite_float(
            max_drawdown, "max_drawdown", strictly_positive=True
        )

    # Initialize all components with unified inventory limit
    simulator = MarketSimulator(seed=seed, regime=regime)
    strategy = MarketMakingStrategy(max_inventory=max_inventory)
    risk_manager = RiskManager(
        max_inventory=max_inventory,
        max_order_size=max_order_size,
        max_drawdown=max_drawdown,
        cooldown_steps=cooldown_steps,
    )
    execution = ExecutionEngine(
        risk_manager,
        maker_fee_rate=maker_fee_rate,
        taker_fee_rate=taker_fee_rate,
        tick_size=simulator.tick_size,
    )
    tracker = PerformanceTracker()

    recorded_trade_count = 0

    # Run the market simulation
    for _ in range(steps):
        market = simulator.step()

        # Generate quotes using current inventory and strictly causal estimators
        quote = strategy.generate_quote(
            market,
            inventory=execution.inventory,
        )

        # Place our buy and sell orders against the current market
        execution.place_quotes(
            quote,
            market.timestamp,
            market=market,
            skip_unchanged=skip_unchanged,
        )

        # Simulate an incoming market order
        incoming_side, incoming_quantity = simulator.next_market_order()

        # Process possible executions with price-aware book depth matching
        execution.process_market_order(
            incoming_side,
            incoming_quantity,
            market.timestamp,
            market=market,
        )

        # Wire newly executed trades exactly once to strategy markout tracker
        if len(execution.trades) > recorded_trade_count:
            new_trades = execution.trades[recorded_trade_count:]
            strategy.record_trades(new_trades)
            recorded_trade_count = len(execution.trades)

        # Record performance and update drawdown circuit breaker
        tracker.record(execution, market.mid_price)
        current_drawdown = max(0.0, tracker.peak_equity - tracker.equity_history[-1])
        risk_manager.update_drawdown(
            current_drawdown, inventory=execution.inventory
        )

    results = tracker.calculate(execution)
    results["circuit_breaker_trips"] = risk_manager.circuit_breaker_trips
    results["risk_off"] = risk_manager.risk_off
    results["max_inventory_limit"] = max_inventory
    return results


def main():
    print("=" * 50)
    print("   ADVERSARIAL MARKET-MAKING AGENT")
    print("=" * 50)

    results = run_simulation(steps=500, seed=42)

    print("\nSIMULATION RESULTS")
    print("-" * 50)
    print(f"Total P&L:            {results['total_pnl']:.4f}")
    print(f"Maximum Drawdown:     {results['max_drawdown']:.4f}")
    print(f"Number of Trades:     {results['trade_count']}")
    print(f"Filled Quantity:      {results['filled_quantity']}")
    print(f"Submitted Quantity:   {results['submitted_quantity']}")
    print(f"Fill Rate:            {results['fill_rate']:.2%}")
    print(f"Total Fees:           {results['total_fees']:.4f}")
    print(f"Maker Volume:         {results['maker_volume']}")
    print(f"Taker Volume:         {results['taker_volume']}")
    print(f"Maximum Inventory:    {results['max_inventory']}")
    print(f"Final Inventory:      {results['final_inventory']}")
    print(f"Circuit Breaker Trips:{results['circuit_breaker_trips']}")
    print(f"Risk-Off Active:      {results['risk_off']}")
    print("-" * 50)
    print("Simulation completed successfully.")


if __name__ == "__main__":
    main()
