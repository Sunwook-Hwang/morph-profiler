import unittest

from morph.analyze import report_markdown, summarize_records


class ReportTest(unittest.TestCase):
    def test_summary_infers_candidate_tile_boundary(self) -> None:
        records = [
            _gemm_record(m=15, median_ms=1.0),
            _gemm_record(m=16, median_ms=2.2),
            _gemm_record(m=17, median_ms=2.1),
        ]

        summary = summarize_records(records, input_name="boundary.jsonl")

        self.assertEqual(summary["boundary_sensitivity"][0]["candidate_multiple"], 16)
        self.assertEqual(summary["hardware_estimates"]["candidate_m_tile_multiple"]["estimate"], 16)
        self.assertIn("confidence", summary["hardware_estimates"]["candidate_m_tile_multiple"])
        self.assertIn("Candidate tile", report_markdown(summary))

    def test_summary_preserves_tiny_nonzero_compute_estimate(self) -> None:
        records = [
            {
                "backend": {"name": "numpy", "device": "host", "runtime": "numpy", "metadata": {}},
                "case": {"workload": "gemm", "m": 4, "n": 4, "k": 4, "dtype": "float32"},
                "warmup": 0,
                "repeat": 1,
                "latencies_ms": [1.0],
                "median_ms": 1.0,
                "p95_ms": 1.0,
                "tops": 0.000004123,
                "gbps": 0.0,
            }
        ]

        summary = summarize_records(records, input_name="tiny.jsonl")

        self.assertEqual(summary["hardware_estimates"]["sustained_compute_tops"]["estimate"], 0.000004123)

    def test_summary_includes_hardware_estimates_and_report(self) -> None:
        records = [
            {
                "backend": {
                    "name": "torch-cuda",
                    "device": "NVIDIA Example",
                    "runtime": "torch 2.x",
                    "metadata": {"reported_multiprocessors": 10, "cpu_brand": "Apple Example"},
                },
                "case": {"workload": "gemm", "m": 16, "n": 256, "k": 256, "dtype": "float32"},
                "warmup": 1,
                "repeat": 3,
                "latencies_ms": [1.0, 1.1, 1.2],
                "median_ms": 1.1,
                "p95_ms": 1.2,
                "tops": 0.001,
                "gbps": 0.0,
            },
            {
                "backend": {
                    "name": "torch-cuda",
                    "device": "NVIDIA Example",
                    "runtime": "torch 2.x",
                    "metadata": {"reported_multiprocessors": 10, "cpu_brand": "Apple Example"},
                },
                "case": {"workload": "memory", "size_mb": 64, "dtype": "float32", "access": "copy"},
                "warmup": 1,
                "repeat": 3,
                "latencies_ms": [2.0, 2.1, 2.2],
                "median_ms": 2.1,
                "p95_ms": 2.2,
                "tops": 0.0,
                "gbps": 63.9,
            },
        ]

        summary = summarize_records(records, input_name="sample.jsonl")
        self.assertEqual(summary["best_memory_bandwidth"]["gbps"], 63.9)
        self.assertEqual(summary["hardware_estimates"]["reported_multiprocessors"]["estimate"], 10)
        self.assertEqual(summary["hardware_estimates"]["reported_cpu_brand"]["estimate"], "Apple Example")

        markdown = report_markdown(summary)
        self.assertIn("# Morph Report", markdown)
        self.assertIn("Peak memory bandwidth", markdown)
        self.assertIn("reported_multiprocessors", markdown)

    def test_memory_estimate_evidence_names_access_pattern(self) -> None:
        records = [
            {
                "backend": {"name": "numpy", "device": "host", "runtime": "numpy", "metadata": {}},
                "case": {"workload": "memory", "size_mb": 64, "dtype": "float32", "access": "read"},
                "warmup": 0,
                "repeat": 1,
                "latencies_ms": [1.0],
                "median_ms": 1.0,
                "p95_ms": 1.0,
                "tops": 0.0,
                "gbps": 64.0,
            }
        ]

        summary = summarize_records(records, input_name="read.jsonl")

        self.assertEqual(
            summary["hardware_estimates"]["sustained_memory_bandwidth_gbps"]["evidence"],
            "best memory read workload",
        )


def _gemm_record(m: int, median_ms: float) -> dict:
    return {
        "backend": {"name": "numpy", "device": "host", "runtime": "numpy", "metadata": {}},
        "case": {"workload": "gemm", "m": m, "n": 256, "k": 256, "dtype": "float32"},
        "warmup": 0,
        "repeat": 3,
        "latencies_ms": [median_ms],
        "median_ms": median_ms,
        "p95_ms": median_ms,
        "tops": 0.001,
        "gbps": 0.0,
    }


if __name__ == "__main__":
    unittest.main()
