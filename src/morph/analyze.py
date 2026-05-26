from __future__ import annotations

import json
from pathlib import Path

from morph.measure import read_jsonl


def summarize(input_path: Path, output_path: Path | None = None) -> dict:
    records = read_jsonl(input_path)
    if not records:
        raise ValueError(f"No measurements found in {input_path}")

    sorted_by_tops = sorted(records, key=lambda item: item["tops"], reverse=True)
    sorted_by_latency = sorted(records, key=lambda item: item["median_ms"])
    summary = {
        "input": str(input_path),
        "count": len(records),
        "backend": records[0]["backend"],
        "best_tops": _compact(sorted_by_tops[0]),
        "lowest_latency": _compact(sorted_by_latency[0]),
        "shape_discontinuities": _find_discontinuities(records),
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    return summary


def _compact(record: dict) -> dict:
    return {
        "case": record["case"],
        "median_ms": record["median_ms"],
        "p95_ms": record["p95_ms"],
        "tops": record["tops"],
    }


def _find_discontinuities(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, int, str], list[dict]] = {}
    for record in records:
        case = record["case"]
        key = (case["n"], case["k"], case["dtype"])
        grouped.setdefault(key, []).append(record)

    findings: list[dict] = []
    for (n, k, dtype), group in grouped.items():
        ordered = sorted(group, key=lambda item: item["case"]["m"])
        for prev, current in zip(ordered, ordered[1:]):
            prev_ms = prev["median_ms"]
            current_ms = current["median_ms"]
            if prev_ms <= 0:
                continue
            ratio = current_ms / prev_ms
            if ratio >= 1.5 or ratio <= 0.67:
                findings.append(
                    {
                        "axis": "m",
                        "n": n,
                        "k": k,
                        "dtype": dtype,
                        "from": prev["case"]["m"],
                        "to": current["case"]["m"],
                        "latency_ratio": ratio,
                    }
                )
    return findings
