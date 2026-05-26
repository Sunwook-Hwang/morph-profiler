import unittest

from morph.sweep import build_cases, parse_int_list, preset_values


class SweepTest(unittest.TestCase):
    def test_parse_int_list(self) -> None:
        self.assertEqual(parse_int_list("1, 2,3"), [1, 2, 3])

    def test_parse_int_list_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            parse_int_list(",")

    def test_boundary_preset_has_boundary_neighbors(self) -> None:
        ms, ns, ks = preset_values("boundary")
        self.assertEqual([15, 16, 17], ms[:3])
        self.assertEqual([256], ns)
        self.assertEqual([256], ks)

    def test_build_cases_cartesian_product(self) -> None:
        cases = build_cases([1, 2], [3], [4, 5], "float32")
        self.assertEqual(
            [(case.m, case.n, case.k) for case in cases],
            [
                (1, 3, 4),
                (1, 3, 5),
                (2, 3, 4),
                (2, 3, 5),
            ],
        )


if __name__ == "__main__":
    unittest.main()
