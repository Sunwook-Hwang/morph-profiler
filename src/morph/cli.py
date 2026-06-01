from __future__ import annotations

import argparse
import json
from pathlib import Path

from morph.analyze import report_markdown, summarize
from morph.backend import create_backend
from morph.measure import measure_case, write_jsonl
from morph.sweep import (
    build_cases,
    build_memory_cases,
    memory_preset_values,
    parse_int_list,
    parse_size_mb_list,
    preset_values,
)


GEMM_PRESETS = {"boundary", "square", "skinny"}
MEMORY_PRESETS = {"bandwidth"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="morph")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-backends", help="List known backend names")

    run_parser = subparsers.add_parser("run", help="Run a workload sweep")
    run_parser.add_argument("--backend", default="numpy")
    run_parser.add_argument("--workload", choices=["gemm", "memory", "all"], default="gemm")
    run_parser.add_argument("--preset")
    run_parser.add_argument("--m", default="256")
    run_parser.add_argument("--n", default="256")
    run_parser.add_argument("--k", default="256")
    run_parser.add_argument("--size-mb", default="1,4,16,64,256")
    run_parser.add_argument("--memory-access", choices=["copy", "read", "write"], default="copy")
    run_parser.add_argument("--dtype", default="float32")
    run_parser.add_argument("--warmup", type=int, default=5)
    run_parser.add_argument("--repeat", type=int, default=20)
    run_parser.add_argument("--black-box", action="store_true")
    run_parser.add_argument("--out", type=Path, required=True)

    analyze_parser = subparsers.add_parser("analyze", help="Summarize a JSONL result file")
    analyze_parser.add_argument("input", type=Path)
    analyze_parser.add_argument("--out", type=Path)

    report_parser = subparsers.add_parser("report", help="Write a Markdown report from JSONL results")
    report_parser.add_argument("input", type=Path)
    report_parser.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "list-backends":
        print("numpy")
        print("mlx optional")
        print("metal planned")
        print("torch-cuda optional")
        print("qnn planned")
        print("snpe planned")
        print("onnxruntime planned")
        return 0
    if args.command == "run":
        return _run(args)
    if args.command == "analyze":
        summary = summarize(args.input, args.out)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "report":
        summary = summarize(args.input)
        markdown = report_markdown(summary)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
        print(f"Wrote report to {args.out}")
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


def _run(args: argparse.Namespace) -> int:
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")

    _validate_preset(args.workload, args.preset)

    cases = []
    if args.workload in {"gemm", "all"}:
        if args.preset:
            ms, ns, ks = preset_values(args.preset)
        else:
            ms = parse_int_list(args.m)
            ns = parse_int_list(args.n)
            ks = parse_int_list(args.k)
        cases.extend(build_cases(ms, ns, ks, args.dtype))

    if args.workload in {"memory", "all"}:
        if args.workload == "memory" and args.preset == "bandwidth":
            sizes_mb = memory_preset_values(args.preset)
        else:
            sizes_mb = parse_size_mb_list(args.size_mb)
        cases.extend(build_memory_cases(sizes_mb, args.dtype, args.memory_access))

    backend = create_backend(args.backend, black_box=args.black_box)
    measurements = [measure_case(backend, case, args.warmup, args.repeat) for case in cases]
    write_jsonl(args.out, measurements)
    print(f"Wrote {len(measurements)} measurements to {args.out}")
    return 0


def _validate_preset(workload: str, preset: str | None) -> None:
    if preset is None:
        return
    if workload == "gemm" and preset not in GEMM_PRESETS:
        raise ValueError(f"Preset {preset!r} is not compatible with GEMM workloads")
    if workload == "memory" and preset not in MEMORY_PRESETS:
        raise ValueError(f"Preset {preset!r} is not compatible with memory workloads")
    if workload == "all" and preset not in GEMM_PRESETS:
        raise ValueError(f"Preset {preset!r} is not compatible with all workloads")


if __name__ == "__main__":
    raise SystemExit(main())
