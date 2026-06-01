from pathlib import Path
import unittest

from morph.backend import BackendInfo, GemmCase, MemoryCase, NumpyBackend
from morph.measure import measure_case, read_jsonl, write_jsonl


class FakeBackend:
    def info(self) -> BackendInfo:
        return BackendInfo(name="fake", device="test", runtime="unit", metadata={})

    def run_gemm(self, case: GemmCase) -> None:
        _ = case.ops

    def run_memory(self, case: MemoryCase) -> None:
        _ = case.bytes_moved


class MeasureTest(unittest.TestCase):
    def test_measure_case_smoke(self) -> None:
        try:
            backend = NumpyBackend()
        except RuntimeError as exc:
            self.skipTest(str(exc))

        measurement = measure_case(backend, GemmCase(4, 4, 4, "float32"), warmup=1, repeat=2)

        self.assertGreater(measurement.median_ms, 0)
        self.assertEqual(len(measurement.latencies_ms), 2)

        output = Path("/tmp/morph-test-result.jsonl")
        write_jsonl(output, [measurement])
        records = read_jsonl(output)
        self.assertEqual(records[0]["case"]["m"], 4)

    def test_measure_memory_case_reports_bandwidth(self) -> None:
        measurement = measure_case(
            FakeBackend(), MemoryCase(size_mb=1, dtype="float32", access="copy"), warmup=0, repeat=2
        )

        self.assertEqual(measurement.tops, 0.0)
        self.assertGreater(measurement.gbps, 0.0)
        self.assertEqual(measurement.case.workload, "memory")


if __name__ == "__main__":
    unittest.main()
