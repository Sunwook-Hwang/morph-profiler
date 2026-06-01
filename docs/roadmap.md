# Roadmap

## Phase 1: Portable Core

- Stable JSONL result schema.
- NumPy backend for smoke testing and CPU baselines.
- Boundary, square, and skinny GEMM presets.
- Basic discontinuity detector for shape sweeps.
- Mixed GEMM and memory-bandwidth runs with Markdown reports.
- Boundary sensitivity scoring and candidate M tile multiple estimates.

## Phase 2: Apple M-Series

- Add MLX backend for easy Apple Silicon setup.
- Add Metal/MPS backend for lower-level control where practical.
- Record chip model, OS version, power mode, and thermal state hints.
- Add FP32, FP16, BF16, and INT8 coverage where supported.

## Phase 3: NVIDIA RTX

- Add PyTorch CUDA backend.
- Add CuPy backend for lightweight GEMM probes.
- Capture CUDA version, driver version, GPU name, SM count, and clock metadata.
- Add CUDA event timing to reduce host-side timing noise.

## Phase 4: Qualcomm

- Add ONNX Runtime execution-provider path.
- Add QNN/SNPE runners where SDK availability allows.
- Keep model generation deterministic so artifacts can be shared without proprietary inputs.
- Separate DSP/NPU/GPU/CPU execution-provider results in metadata.

## Phase 5: Inference Reports

- Heatmap output for M/N/K sweeps.
- Broader boundary sensitivity scoring across M, N, and K.
- Candidate tile-size inference with stronger confidence labels.
- Roofline-style compute-vs-bandwidth probes.
- Public, reproducible benchmark bundles.

## Non-Goals

- Claim exact private microarchitecture facts from timing alone.
- Publish confidential vendor information.
- Depend on one proprietary SDK for the core tool.
