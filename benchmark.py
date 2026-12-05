"""Command-line runner for the multi-regime market-making benchmark."""

import argparse
import sys
from pathlib import Path

from src.market_maker.benchmarking import (
    DEFAULT_REGIMES,
    format_terminal_summary,
    report_to_csv,
    report_to_json,
    run_benchmark_suite,
)


def _parse_csv_ints(value: str) -> list[int]:
    try:
        parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return parsed


def _parse_regimes(value: str) -> list[str]:
    regimes = [item.strip() for item in value.split(",") if item.strip()]
    if not regimes:
        raise argparse.ArgumentTypeError("at least one regime is required")
    invalid = sorted(set(regimes) - set(DEFAULT_REGIMES))
    if invalid:
        raise argparse.ArgumentTypeError(
            f"unknown regime(s): {', '.join(invalid)}; choose from: {', '.join(DEFAULT_REGIMES)}"
        )
    return regimes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare the adaptive market maker with a fixed-spread baseline."
    )
    parser.add_argument(
        "--seeds", type=_parse_csv_ints, default=list(range(1, 11)),
        help="comma-separated random seeds (default: 1,2,...,10)",
    )
    parser.add_argument(
        "--steps", type=int, default=500,
        help="simulation steps per seed and regime (default: 500)",
    )
    parser.add_argument(
        "--regimes", type=_parse_regimes, default=list(DEFAULT_REGIMES),
        help=f"comma-separated regimes (default: {','.join(DEFAULT_REGIMES)})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("benchmark_results"),
        help="directory for JSON and CSV reports (default: benchmark_results)",
    )
    def parse_drawdown(value: str) -> float | None:
        if value.lower() == "none":
            return None
        try:
            return float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("max-drawdown must be a positive number or 'none'") from exc

    parser.add_argument(
        "--max-drawdown", type=parse_drawdown, default=100.0,
        help="drawdown circuit-breaker threshold; use 'none' to disable",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.steps < 1:
        parser.error("--steps must be a positive integer")
    if args.max_drawdown is not None and args.max_drawdown <= 0:
        parser.error("--max-drawdown must be positive")

    try:
        report = run_benchmark_suite(
            regimes=args.regimes,
            seeds=args.seeds,
            steps=args.steps,
            max_drawdown=args.max_drawdown,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)

        outputs = {
            "benchmark_report.json": report_to_json(report),
            "benchmark_summary.csv": report_to_csv(report, "summary"),
            "benchmark_episodes.csv": report_to_csv(report, "episodes"),
        }
        for filename, content in outputs.items():
            (args.output_dir / filename).write_text(content, encoding="utf-8")

        print(format_terminal_summary(report))
        print("\nReports saved:")
        for filename in outputs:
            print(f"  {args.output_dir / filename}")
        return 0
    except (ValueError, OSError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
