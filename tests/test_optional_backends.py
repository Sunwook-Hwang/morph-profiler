import tomllib
import unittest
from pathlib import Path

from morph.backend import create_backend


class OptionalBackendTest(unittest.TestCase):
    def test_optional_backend_extras_are_declared(self) -> None:
        pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

        extras = pyproject["project"]["optional-dependencies"]
        self.assertIn("mlx", extras)
        self.assertIn("cuda", extras)

    def test_mlx_backend_is_lazy_optional_dependency(self) -> None:
        try:
            create_backend("mlx")
        except RuntimeError as exc:
            self.assertIn("MLX", str(exc).upper())

    def test_cuda_backend_is_lazy_optional_dependency(self) -> None:
        try:
            create_backend("cuda")
        except RuntimeError as exc:
            self.assertTrue("CUDA" in str(exc).upper() or "PYTORCH" in str(exc).upper())


if __name__ == "__main__":
    unittest.main()
