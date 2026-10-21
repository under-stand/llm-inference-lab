import unittest
from unittest.mock import Mock

from llmbench.benchmark import _summary, percentile
from llmbench.client import RequestResult


class BenchmarkTest(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 50.0), 2.5)
        self.assertIsNone(percentile([], 95.0))

    def test_summary_counts_errors_and_tokens(self):
        results = [
            RequestResult(True, 10.0, 2.0, 1.0, 4, "ok"),
            RequestResult(False, 20.0, None, None, 0, "", "timeout"),
        ]
        summary = _summary(results, 100.0)
        self.assertEqual(summary["successes"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["generated_tokens"], 4)
        self.assertEqual(summary["error_messages"], ["timeout"])

    def test_warmup_is_excluded_from_measured_summary(self):
        from llmbench.benchmark import run_benchmark

        client = Mock()
        client.complete.return_value = RequestResult(True, 1.0, 0.5, None, 2, "ok")
        result = run_benchmark(client, "model", "prompt", 2, 1, 4, True, 17, warmup_requests=3)

        self.assertEqual(result["warmup"]["requests"], 3)
        self.assertEqual(result["summary"]["requests"], 2)
        self.assertEqual(client.complete.call_count, 5)

    def test_negative_warmup_is_rejected(self):
        from llmbench.benchmark import run_benchmark

        with self.assertRaises(ValueError):
            run_benchmark(Mock(), "model", "prompt", 1, 1, 4, True, 17, warmup_requests=-1)


if __name__ == "__main__":
    unittest.main()
