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

## Quick Start

```bash
conda env create -f environment.yml
conda activate morph
morph run --backend numpy --preset boundary --out results/boundary.jsonl
morph analyze results/boundary.jsonl --out results/boundary-summary.json
```

## Example

```bash
morph run \
  --backend numpy \
  --m 15,16,17,31,32,33,63,64,65,127,128,129 \
  --n 256 \
  --k 256 \
  --dtype float32 \
  --warmup 5 \
  --repeat 30 \
  --out results/m-sweep.jsonl
```

## Project Principles

- Be honest about inference confidence.
- Separate hardware effects from framework/compiler/runtime effects where possible.
- Keep raw measurements, not only summaries.
- Prefer portable experiment descriptions over one-off scripts.
- Avoid vendor-confidential claims unless backed by public documentation.

## Status

Early scaffold. The first working backend is NumPy so the CLI, result schema, and analysis flow are testable everywhere. Hardware-specific backends will be added behind the same interface.
