from pathlib import Path
import unittest

from morph.backend import GemmCase, NumpyBackend
from morph.measure import measure_case, read_jsonl, write_jsonl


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


if __name__ == "__main__":
    unittest.main()
