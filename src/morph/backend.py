from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class BackendInfo:
    name: str
    device: str
    runtime: str


@dataclass(frozen=True)
class GemmCase:
    m: int
    n: int
    k: int
    dtype: str

    @property
    def ops(self) -> int:
        return 2 * self.m * self.n * self.k


class Backend(Protocol):
    def info(self) -> BackendInfo:
        ...

    def run_gemm(self, case: GemmCase) -> None:
        ...


class NumpyBackend:
    def __init__(self, seed: int = 0) -> None:
        try:
            import numpy as np
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "The numpy backend requires numpy. Install the project with "
                '`python -m pip install -e ".[dev]"`.'
            ) from exc

        self._rng = np.random.default_rng(seed)
        self._np = np
        self._cache: dict[GemmCase, tuple[object, object]] = {}

    def info(self) -> BackendInfo:
        return BackendInfo(name="numpy", device="host", runtime=f"numpy {self._np.__version__}")

    def run_gemm(self, case: GemmCase) -> None:
        a, b = self._inputs(case)
        self._np.matmul(a, b)

    def _inputs(self, case: GemmCase) -> tuple[object, object]:
        cached = self._cache.get(case)
        if cached is not None:
            return cached

        dtype = self._np.dtype(case.dtype)
        a = self._rng.standard_normal((case.m, case.k), dtype=self._np.float32).astype(
            dtype, copy=False
        )
        b = self._rng.standard_normal((case.k, case.n), dtype=self._np.float32).astype(
            dtype, copy=False
        )
        self._cache[case] = (a, b)
        return a, b


def create_backend(name: str) -> Backend:
    normalized = name.lower()
    if normalized == "numpy":
        return NumpyBackend()
    if normalized in {"metal", "mps", "mlx", "cuda", "qnn", "snpe", "onnxruntime"}:
        raise NotImplementedError(
            f"{name} backend is planned but not implemented yet. Use --backend numpy for now."
        )
    raise ValueError(f"Unknown backend: {name}")
