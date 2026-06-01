from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class BackendInfo:
    name: str
    device: str
    runtime: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class GemmCase:
    m: int
    n: int
    k: int
    dtype: str
    workload: str = "gemm"

    @property
    def ops(self) -> int:
        return 2 * self.m * self.n * self.k


@dataclass(frozen=True)
class MemoryCase:
    size_mb: int
    dtype: str
    access: str = "copy"
    workload: str = "memory"

    @property
    def bytes_moved(self) -> int:
        size_bytes = self.size_mb * 1024 * 1024
        if self.access == "copy":
            return size_bytes * 2
        return size_bytes


WorkloadCase = GemmCase | MemoryCase


class Backend(Protocol):
    def info(self) -> BackendInfo:
        ...

    def run_gemm(self, case: GemmCase) -> None:
        ...

    def run_memory(self, case: MemoryCase) -> None:
        ...


class NumpyBackend:
    def __init__(self, seed: int = 0, include_metadata: bool = True) -> None:
        try:
            import numpy as np
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "The numpy backend requires numpy. Install the project with "
                '`python -m pip install -e ".[dev]"`.'
            ) from exc

        self._rng = np.random.default_rng(seed)
        self._np = np
        self._include_metadata = include_metadata
        self._gemm_cache: dict[GemmCase, tuple[object, object]] = {}
        self._memory_cache: dict[MemoryCase, tuple[object, object]] = {}

    def info(self) -> BackendInfo:
        metadata: dict[str, object] = {}
        device = "host"
        runtime = f"numpy {self._np.__version__}"
        if self._include_metadata:
            metadata = {
                "machine": platform.machine(),
                "processor": platform.processor(),
                "python": platform.python_version(),
            }
        else:
            device = "redacted"
            runtime = "redacted"
        return BackendInfo(
            name="numpy",
            device=device,
            runtime=runtime,
            metadata=metadata,
        )

    def run_gemm(self, case: GemmCase) -> None:
        a, b = self._inputs(case)
        self._np.matmul(a, b)

    def run_memory(self, case: MemoryCase) -> None:
        source, target = self._memory_inputs(case)
        if case.access == "copy":
            self._np.copyto(target, source)
            return
        if case.access == "read":
            float(source.sum())
            return
        if case.access == "write":
            target.fill(1)
            return
        raise ValueError(f"Unknown memory access pattern: {case.access}")

    def _inputs(self, case: GemmCase) -> tuple[object, object]:
        cached = self._gemm_cache.get(case)
        if cached is not None:
            return cached

        dtype = self._np.dtype(case.dtype)
        a = self._rng.standard_normal((case.m, case.k), dtype=self._np.float32).astype(
            dtype, copy=False
        )
        b = self._rng.standard_normal((case.k, case.n), dtype=self._np.float32).astype(
            dtype, copy=False
        )
        self._gemm_cache[case] = (a, b)
        return a, b

    def _memory_inputs(self, case: MemoryCase) -> tuple[object, object]:
        cached = self._memory_cache.get(case)
        if cached is not None:
            return cached

        dtype = self._np.dtype(case.dtype)
        item_count = max(1, (case.size_mb * 1024 * 1024) // dtype.itemsize)
        source = self._rng.standard_normal(item_count, dtype=self._np.float32).astype(
            dtype, copy=False
        )
        target = self._np.empty_like(source)
        self._memory_cache[case] = (source, target)
        return source, target


class TorchCudaBackend:
    def __init__(self, seed: int = 0, include_metadata: bool = True) -> None:
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "The CUDA backend requires PyTorch. Install a CUDA-enabled torch build."
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch is installed, but CUDA is not available.")

        torch.manual_seed(seed)
        self._torch = torch
        self._device = torch.device("cuda")
        self._include_metadata = include_metadata
        self._gemm_cache: dict[GemmCase, tuple[object, object]] = {}
        self._memory_cache: dict[MemoryCase, tuple[object, object]] = {}

    def info(self) -> BackendInfo:
        torch = self._torch
        props = torch.cuda.get_device_properties(self._device)
        metadata: dict[str, object] = {}
        device = torch.cuda.get_device_name(self._device)
        runtime = f"torch {torch.__version__}"
        if self._include_metadata:
            metadata = {
                "reported_multiprocessors": props.multi_processor_count,
                "reported_total_memory_bytes": props.total_memory,
                "reported_cuda_capability": f"{props.major}.{props.minor}",
            }
        else:
            device = "redacted"
            runtime = "redacted"
        return BackendInfo(
            name="torch-cuda",
            device=device,
            runtime=runtime,
            metadata=metadata,
        )

    def run_gemm(self, case: GemmCase) -> None:
        a, b = self._inputs(case)
        self._torch.matmul(a, b)
        self._torch.cuda.synchronize()

    def run_memory(self, case: MemoryCase) -> None:
        source, target = self._memory_inputs(case)
        if case.access == "copy":
            target.copy_(source)
        elif case.access == "read":
            source.sum()
        elif case.access == "write":
            target.fill_(1)
        else:
            raise ValueError(f"Unknown memory access pattern: {case.access}")
        self._torch.cuda.synchronize()

    def _inputs(self, case: GemmCase) -> tuple[object, object]:
        cached = self._gemm_cache.get(case)
        if cached is not None:
            return cached

        torch = self._torch
        dtype = _torch_dtype(torch, case.dtype)
        a = torch.randn((case.m, case.k), device=self._device, dtype=dtype)
        b = torch.randn((case.k, case.n), device=self._device, dtype=dtype)
        self._gemm_cache[case] = (a, b)
        return a, b

    def _memory_inputs(self, case: MemoryCase) -> tuple[object, object]:
        cached = self._memory_cache.get(case)
        if cached is not None:
            return cached

        torch = self._torch
        dtype = _torch_dtype(torch, case.dtype)
        item_size = torch.empty((), dtype=dtype).element_size()
        item_count = max(1, (case.size_mb * 1024 * 1024) // item_size)
        source = torch.randn((item_count,), device=self._device, dtype=dtype)
        target = torch.empty_like(source)
        self._memory_cache[case] = (source, target)
        return source, target


class MlxBackend:
    def __init__(self, seed: int = 0, include_metadata: bool = True) -> None:
        try:
            import mlx.core as mx
        except ModuleNotFoundError as exc:
            raise RuntimeError("The MLX backend requires mlx. Install it with `pip install mlx`.") from exc

        mx.random.seed(seed)
        self._mx = mx
        self._include_metadata = include_metadata
        self._gemm_cache: dict[GemmCase, tuple[object, object]] = {}
        self._memory_cache: dict[MemoryCase, tuple[object, object]] = {}

    def info(self) -> BackendInfo:
        metadata: dict[str, object] = {}
        device = "apple"
        runtime = f"mlx {getattr(self._mx, '__version__', 'unknown')}"
        if self._include_metadata:
            metadata = _apple_metadata()
        else:
            device = "redacted"
            runtime = "redacted"
        return BackendInfo(name="mlx", device=device, runtime=runtime, metadata=metadata)

    def run_gemm(self, case: GemmCase) -> None:
        a, b = self._inputs(case)
        result = self._mx.matmul(a, b)
        self._mx.eval(result)

    def run_memory(self, case: MemoryCase) -> None:
        source, _target = self._memory_inputs(case)
        if case.access == "copy":
            result = self._mx.array(source)
        elif case.access == "read":
            result = self._mx.sum(source)
        elif case.access == "write":
            result = self._mx.ones_like(source)
        else:
            raise ValueError(f"Unknown memory access pattern: {case.access}")
        self._mx.eval(result)

    def _inputs(self, case: GemmCase) -> tuple[object, object]:
        cached = self._gemm_cache.get(case)
        if cached is not None:
            return cached

        mx = self._mx
        dtype = _mlx_dtype(mx, case.dtype)
        a = mx.random.normal((case.m, case.k), dtype=dtype)
        b = mx.random.normal((case.k, case.n), dtype=dtype)
        self._gemm_cache[case] = (a, b)
        return a, b

    def _memory_inputs(self, case: MemoryCase) -> tuple[object, object]:
        cached = self._memory_cache.get(case)
        if cached is not None:
            return cached

        mx = self._mx
        dtype = _mlx_dtype(mx, case.dtype)
        item_size = self._np_item_size(case.dtype)
        item_count = max(1, (case.size_mb * 1024 * 1024) // item_size)
        source = mx.random.normal((item_count,), dtype=dtype)
        target = mx.zeros((item_count,), dtype=dtype)
        self._memory_cache[case] = (source, target)
        return source, target

    @staticmethod
    def _np_item_size(dtype: str) -> int:
        if dtype in {"float16", "bfloat16", "int16"}:
            return 2
        if dtype in {"float64", "int64"}:
            return 8
        if dtype in {"int8", "uint8"}:
            return 1
        return 4


def _torch_dtype(torch: object, dtype: str) -> object:
    try:
        return getattr(torch, dtype)
    except AttributeError as exc:
        raise ValueError(f"Unsupported torch dtype: {dtype}") from exc


def _mlx_dtype(mx: object, dtype: str) -> object:
    try:
        return getattr(mx, dtype)
    except AttributeError as exc:
        raise ValueError(f"Unsupported MLX dtype: {dtype}") from exc


def _apple_metadata() -> dict[str, object]:
    metadata: dict[str, object] = {
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    try:
        output = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        output = ""
    if output:
        metadata["cpu_brand"] = output
    return metadata


def create_backend(name: str, black_box: bool = False) -> Backend:
    normalized = name.lower()
    if normalized == "numpy":
        return NumpyBackend(include_metadata=not black_box)
    if normalized == "mlx":
        return MlxBackend(include_metadata=not black_box)
    if normalized in {"cuda", "torch-cuda", "pytorch-cuda"}:
        return TorchCudaBackend(include_metadata=not black_box)
    if normalized in {"metal", "mps", "qnn", "snpe", "onnxruntime"}:
        raise NotImplementedError(
            f"{name} backend is planned but not implemented yet. Use --backend numpy for now."
        )
    raise ValueError(f"Unknown backend: {name}")
