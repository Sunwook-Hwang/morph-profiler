from __future__ import annotations

import argparse
import json
from pathlib import Path

from morph.analyze import summarize
from morph.backend import create_backend
from morph.measure import measure_case, write_jsonl
from morph.sweep import build_cases, parse_int_list, preset_values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="morph")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-backends", help="List known backend names")

    run_parser = subparsers.add_parser("run", help="Run a matrix workload sweep")
    run_parser.add_argument("--backend", default="numpy")
    run_parser.add_argument("--preset", choices=["boundary", "square", "skinny"])
    run_parser.add_argument("--m", default="256")
    run_parser.add_argument("--n", default="256")
    run_parser.add_argument("--k", default="256")
    run_parser.add_argument("--dtype", default="float32")
    run_parser.add_argument("--warmup", type=int, default=5)
    run_parser.add_argument("--repeat", type=int, default=20)
    run_parser.add_argument("--out", type=Path, required=True)

    analyze_parser = subparsers.add_parser("analyze", help="Summarize a JSONL result file")
    analyze_parser.add_argument("input", type=Path)
    analyze_parser.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    if args.command == "list-backends":
        print("numpy")
        print("mlx planned")
        print("metal planned")
        print("cuda planned")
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
    raise AssertionError(f"Unhandled command: {args.command}")


def _run(args: argparse.Namespace) -> int:
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")

    if args.preset:
        ms, ns, ks = preset_values(args.preset)
    else:
        ms = parse_int_list(args.m)
        ns = parse_int_list(args.n)
        ks = parse_int_list(args.k)

    backend = create_backend(args.backend)
    cases = build_cases(ms, ns, ks, args.dtype)
    measurements = [measure_case(backend, case, args.warmup, args.repeat) for case in cases]
    write_jsonl(args.out, measurements)
    print(f"Wrote {len(measurements)} measurements to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
