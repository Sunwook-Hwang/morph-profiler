from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from morph.backend import Backend, BackendInfo, GemmCase, MemoryCase, WorkloadCase


@dataclass(frozen=True)
class Measurement:
    schema_version: int
    backend: BackendInfo
    case: WorkloadCase
    warmup: int
    repeat: int
    latencies_ms: list[float]
    median_ms: float
    p95_ms: float
    tops: float
    gbps: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def measure_case(backend: Backend, case: WorkloadCase, warmup: int, repeat: int) -> Measurement:
    for _ in range(warmup):
        _run_case(backend, case)

    latencies_ms: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        _run_case(backend, case)
        end = time.perf_counter_ns()
        latencies_ms.append((end - start) / 1_000_000)

    median_ms = statistics.median(latencies_ms)
    p95_ms = _percentile(latencies_ms, 95)
    tops = _tops(case, median_ms)
    gbps = _gbps(case, median_ms)
    return Measurement(
        schema_version=1,
        backend=backend.info(),
        case=case,
        warmup=warmup,
        repeat=repeat,
        latencies_ms=latencies_ms,
        median_ms=median_ms,
        p95_ms=p95_ms,
        tops=tops,
        gbps=gbps,
    )


def write_jsonl(path: Path, measurements: list[Measurement]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for measurement in measurements:
            handle.write(measurement.to_json())
            handle.write("\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        raise ValueError("Cannot compute percentile for empty values")
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100)
    return ordered[index]


def _run_case(backend: Backend, case: WorkloadCase) -> None:
    if isinstance(case, GemmCase):
        backend.run_gemm(case)
        return
    if isinstance(case, MemoryCase):
        backend.run_memory(case)
        return
    raise TypeError(f"Unsupported workload case: {case!r}")


def _tops(case: WorkloadCase, median_ms: float) -> float:
    if not isinstance(case, GemmCase) or median_ms <= 0:
        return 0.0
    return (case.ops / (median_ms / 1_000)) / 1e12


def _gbps(case: WorkloadCase, median_ms: float) -> float:
    if not isinstance(case, MemoryCase) or median_ms <= 0:
        return 0.0
    return (case.bytes_moved / (median_ms / 1_000)) / 1e9
