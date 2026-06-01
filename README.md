# Morph

Morph is an open-source black-box accelerator profiler for inferring hardware and runtime behavior from matrix workload sweeps.

The goal is not to claim exact private microarchitecture details. Morph collects defensible evidence: latency discontinuities, throughput plateaus, alignment sensitivity, shape preferences, and memory-hierarchy transitions.

## Target Platforms

- Apple M-series: CPU baseline first, then Metal Performance Shaders / MLX.
- NVIDIA RTX GPUs: CUDA / PyTorch / CuPy backends.
- Qualcomm AI accelerators: QNN, SNPE, and ONNX Runtime execution providers.

## What It Measures

- GEMM shape sweeps across M, N, and K.
- Power-of-two boundary probes such as 15/16/17 and 63/64/65.
- Latency, achieved operations per second, and variability.
- Backend metadata and reproducible experiment specs.
- Markdown reports with measured throughput, memory bandwidth, boundary sensitivity,
  and candidate tile-size hints with confidence/evidence.

## Quick Start

```bash
conda env create -f environment.yml
conda activate morph
morph run --backend numpy --preset boundary --out results/boundary.jsonl
morph analyze results/boundary.jsonl --out results/boundary-summary.json
morph report results/boundary.jsonl --out results/boundary-report.md
```

## Example

```bash
morph run \
  --backend numpy \
  --workload gemm \
  --m 15,16,17,31,32,33,63,64,65,127,128,129 \
  --n 256 \
  --k 256 \
  --dtype float32 \
  --warmup 5 \
  --repeat 30 \
  --out results/m-sweep.jsonl
```

Run GEMM and memory-bandwidth probes together:

```bash
morph run \
  --backend numpy \
  --workload all \
  --m 256 \
  --n 256 \
  --k 256 \
  --size-mb 1,4,16,64,256 \
  --out results/evidence.jsonl
morph report results/evidence.jsonl --out results/evidence.md
```

Use `--black-box` to redact public host/device metadata and keep reports timing-only.

Reports intentionally separate measurements from inference. For example, a boundary
sweep may report a candidate M tile multiple when latency changes sharply near a
power-of-two boundary, but the report keeps the evidence and confidence label next
to the estimate.

## Optional Backends

```bash
python -m pip install -e ".[mlx]"   # Apple Silicon / MLX
python -m pip install -e ".[cuda]"  # PyTorch; requires a CUDA-capable torch install/driver
```

The core package only requires NumPy. MLX and CUDA dependencies are optional so result
files and reports stay portable.

## Project Principles

- Be honest about inference confidence.
- Separate hardware effects from framework/compiler/runtime effects where possible.
- Keep raw measurements, not only summaries.
- Prefer portable experiment descriptions over one-off scripts.
- Avoid vendor-confidential claims unless backed by public documentation.

## Status

Early MVP. NumPy is the portable baseline, with optional MLX and PyTorch CUDA backends
behind the same interface. Hardware-specific backend success paths still need real
device validation before they should be treated as benchmark-quality.
