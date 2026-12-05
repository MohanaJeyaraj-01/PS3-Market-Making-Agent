import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark


class TestBenchmarkCLI(unittest.TestCase):
    def test_parses_seed_and_regime_lists(self):
        self.assertEqual(benchmark._parse_csv_ints("2, 5,8"), [2, 5, 8])
        self.assertEqual(benchmark._parse_regimes("normal,informed_toxic"), [
            "normal", "informed_toxic"
        ])

    def test_rejects_empty_or_invalid_lists(self):
        with self.assertRaises(Exception):
            benchmark._parse_csv_ints(" , ")
        with self.assertRaises(Exception):
            benchmark._parse_regimes("normal,not_a_regime")

    def test_smoke_run_writes_json_and_both_csv_reports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "reports"
            exit_code = benchmark.main([
                "--seeds", "5",
                "--steps", "12",
                "--regimes", "normal",
                "--output-dir", str(output_dir),
            ])

            self.assertEqual(exit_code, 0)
            json_path = output_dir / "benchmark_report.json"
            summary_path = output_dir / "benchmark_summary.csv"
            episodes_path = output_dir / "benchmark_episodes.csv"
            self.assertTrue(json_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue(episodes_path.is_file())

            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["metadata"]["seeds"], [5])
            self.assertEqual(report["metadata"]["regimes"], ["normal"])
            self.assertEqual(len(report["summary"]), 2)
            self.assertEqual(len(report["episodes"]), 2)

            with summary_path.open(newline="", encoding="utf-8") as handle:
                summary_rows = list(csv.DictReader(handle))
            with episodes_path.open(newline="", encoding="utf-8") as handle:
                episode_rows = list(csv.DictReader(handle))
            self.assertEqual(len(summary_rows), 2)
            self.assertEqual(len(episode_rows), 2)

    def test_accepts_disabled_drawdown_breaker(self):
        args = benchmark.build_parser().parse_args(["--max-drawdown", "none"])
        self.assertIsNone(args.max_drawdown)


if __name__ == "__main__":
    unittest.main()
