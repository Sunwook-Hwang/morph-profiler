from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from morph.backend import Backend, BackendInfo, GemmCase


@dataclass(frozen=True)
class Measurement:
    backend: BackendInfo
    case: GemmCase
    warmup: int
    repeat: int
    latencies_ms: list[float]
    median_ms: float
    p95_ms: float
    tops: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def measure_case(backend: Backend, case: GemmCase, warmup: int, repeat: int) -> Measurement:
    for _ in range(warmup):
        backend.run_gemm(case)

    latencies_ms: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        backend.run_gemm(case)
        end = time.perf_counter_ns()
        latencies_ms.append((end - start) / 1_000_000)

    median_ms = statistics.median(latencies_ms)
    p95_ms = _percentile(latencies_ms, 95)
    tops = (case.ops / (median_ms / 1_000)) / 1e12 if median_ms > 0 else 0.0
    return Measurement(
        backend=backend.info(),
        case=case,
        warmup=warmup,
        repeat=repeat,
        latencies_ms=latencies_ms,
        median_ms=median_ms,
        p95_ms=p95_ms,
        tops=tops,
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
