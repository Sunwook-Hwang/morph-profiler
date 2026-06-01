from __future__ import annotations

import json
from pathlib import Path

from morph.measure import read_jsonl


def summarize(input_path: Path, output_path: Path | None = None) -> dict:
    records = read_jsonl(input_path)
    if not records:
        raise ValueError(f"No measurements found in {input_path}")

    summary = summarize_records(records, input_name=str(input_path))

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    return summary


def summarize_records(records: list[dict], input_name: str) -> dict:
    if not records:
        raise ValueError("No measurements found")

    gemm_records = [record for record in records if _workload(record) == "gemm"]
    memory_records = [record for record in records if _workload(record) == "memory"]
    sorted_by_latency = sorted(records, key=lambda item: item["median_ms"])
    shape_discontinuities = _find_discontinuities(gemm_records)
    boundary_sensitivity = _boundary_sensitivity(shape_discontinuities)
    summary = {
        "input": input_name,
        "count": len(records),
        "backend": records[0]["backend"],
        "workloads": sorted({_workload(record) for record in records}),
        "best_tops": _compact(max(gemm_records, key=lambda item: item.get("tops", 0.0)))
        if gemm_records
        else None,
        "best_memory_bandwidth": _compact(
            max(memory_records, key=lambda item: item.get("gbps", 0.0))
        )
        if memory_records
        else None,
        "lowest_latency": _compact(sorted_by_latency[0]),
        "shape_discontinuities": shape_discontinuities,
        "boundary_sensitivity": boundary_sensitivity,
        "hardware_estimates": _estimate_hardware(records, boundary_sensitivity),
    }
    return summary


def report_markdown(summary: dict) -> str:
    backend = summary["backend"]
    lines = [
        "# Morph Report",
        "",
        f"- Input: `{summary['input']}`",
        f"- Backend: `{backend['name']}` on `{backend['device']}`",
        f"- Runtime: `{backend['runtime']}`",
        f"- Records: {summary['count']}",
        "",
        "## Performance",
        "",
    ]
    best_tops = summary.get("best_tops")
    if best_tops is not None:
        lines.append(f"- Peak GEMM throughput: {_format_float(best_tops['tops'])} TOPS")
    best_memory = summary.get("best_memory_bandwidth")
    if best_memory is not None:
        lines.append(f"- Peak memory bandwidth: {_format_float(best_memory['gbps'])} GB/s")

    estimates = summary.get("hardware_estimates", {})
    if estimates:
        lines.extend(["", "## Hardware Estimates", ""])
        for name, estimate in estimates.items():
            lines.append(
                "- "
                f"{name}: {estimate['estimate']} "
                f"(confidence: {estimate['confidence']}, evidence: {estimate['evidence']})"
            )

    discontinuities = summary.get("shape_discontinuities", [])
    if discontinuities:
        lines.extend(["", "## Shape Discontinuities", ""])
        for finding in discontinuities:
            lines.append(
                "- "
                f"M {finding['from']} -> {finding['to']} at N={finding['n']}, K={finding['k']}: "
                f"latency ratio {_format_float(finding['latency_ratio'])}"
            )

    boundary_sensitivity = summary.get("boundary_sensitivity", [])
    if boundary_sensitivity:
        lines.extend(["", "## Boundary Sensitivity", ""])
        for finding in boundary_sensitivity:
            lines.append(
                "- "
                f"Candidate tile multiple {finding['candidate_multiple']} on {finding['axis'].upper()}: "
                f"{_format_float(finding['score'])}x latency sensitivity"
            )

    return "\n".join(lines) + "\n"


def _compact(record: dict) -> dict:
    return {
        "case": record["case"],
        "median_ms": record["median_ms"],
        "p95_ms": record["p95_ms"],
        "tops": record.get("tops", 0.0),
        "gbps": record.get("gbps", 0.0),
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


def _estimate_hardware(records: list[dict], boundary_sensitivity: list[dict]) -> dict:
    metadata = records[0].get("backend", {}).get("metadata", {})
    estimates: dict[str, dict] = {}
    for key in (
        "reported_multiprocessors",
        "reported_total_memory_bytes",
        "reported_cuda_capability",
    ):
        if key in metadata:
            estimates[key] = {
                "estimate": metadata[key],
                "confidence": "high",
                "evidence": "public backend metadata",
            }
    if "cpu_brand" in metadata:
        estimates["reported_cpu_brand"] = {
            "estimate": metadata["cpu_brand"],
            "confidence": "high",
            "evidence": "public Apple host metadata",
        }

    best_memory = max(
        (record for record in records if _workload(record) == "memory"),
        key=lambda item: item.get("gbps", 0.0),
        default=None,
    )
    if best_memory is not None:
        access = best_memory.get("case", {}).get("access", "memory")
        estimates["sustained_memory_bandwidth_gbps"] = {
            "estimate": _significant_float(best_memory.get("gbps", 0.0)),
            "confidence": "measured",
            "evidence": f"best memory {access} workload",
        }

    best_gemm = max(
        (record for record in records if _workload(record) == "gemm"),
        key=lambda item: item.get("tops", 0.0),
        default=None,
    )
    if best_gemm is not None:
        estimates["sustained_compute_tops"] = {
            "estimate": _significant_float(best_gemm.get("tops", 0.0)),
            "confidence": "measured",
            "evidence": "best GEMM workload",
        }
    if boundary_sensitivity:
        strongest = max(boundary_sensitivity, key=lambda item: item["score"])
        estimates["candidate_m_tile_multiple"] = {
            "estimate": strongest["candidate_multiple"],
            "confidence": "medium" if strongest["score"] < 2.5 else "high",
            "evidence": (
                f"latency changed {_format_float(strongest['score'])}x around "
                f"M={strongest['candidate_multiple']}"
            ),
        }
    return estimates


def _workload(record: dict) -> str:
    return record.get("case", {}).get("workload", "gemm")


def _format_float(value: float) -> str:
    return f"{value:.4g}"


def _significant_float(value: float) -> float:
    return float(f"{value:.4g}")


def _boundary_sensitivity(discontinuities: list[dict]) -> list[dict]:
    findings: list[dict] = []
    for discontinuity in discontinuities:
        candidate = _power_of_two_boundary(discontinuity["from"], discontinuity["to"])
        if candidate is None:
            continue
        ratio = discontinuity["latency_ratio"]
        score = ratio if ratio >= 1 else 1 / ratio
        findings.append(
            {
                "axis": discontinuity["axis"],
                "candidate_multiple": candidate,
                "from": discontinuity["from"],
                "to": discontinuity["to"],
                "latency_ratio": ratio,
                "score": _significant_float(score),
            }
        )
    return sorted(findings, key=lambda item: item["score"], reverse=True)


def _power_of_two_boundary(previous: int, current: int) -> int | None:
    if _is_power_of_two(current):
        return current
    if _is_power_of_two(previous):
        return previous
    return None


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0
