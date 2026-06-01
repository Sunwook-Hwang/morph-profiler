import unittest

from morph.backend import MemoryCase
from morph.sweep import build_memory_cases, memory_preset_values, parse_size_mb_list


class BandwidthSweepTest(unittest.TestCase):
    def test_parse_size_mb_list(self) -> None:
        self.assertEqual(parse_size_mb_list("1, 4,16"), [1, 4, 16])

    def test_parse_size_mb_list_rejects_non_positive(self) -> None:
        with self.assertRaises(ValueError):
            parse_size_mb_list("1,0")

    def test_memory_preset_has_bandwidth_sizes(self) -> None:
        sizes = memory_preset_values("bandwidth")
        self.assertEqual(sizes[:3], [1, 4, 16])

    def test_build_memory_cases(self) -> None:
        cases = build_memory_cases([1, 4], "float32")
        self.assertEqual(
            cases,
            [
                MemoryCase(size_mb=1, dtype="float32", access="copy"),
                MemoryCase(size_mb=4, dtype="float32", access="copy"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
