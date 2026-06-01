# Experiment Design Notes

Morph treats hardware characterization as evidence gathering. A result should say what was measured, what changed, and what inference is plausible.

## Shape Sweeps

- Sweep one dimension at a time first: M-only, N-only, then K-only.
- Probe boundary neighbors: 15/16/17, 31/32/33, 63/64/65, and similar values.
- Compare square GEMMs against tall-skinny and wide-short GEMMs.
- Repeat the same shape with different data types.

## Timing Rules

- Warm up before measuring.
- Use repeated measurements and report median and p95.
- Keep raw latency samples.
- Prefer device-side timers when the backend supports them.

## Inference Rules

- A throughput jump near a repeated dimension multiple can suggest tile or vector granularity.
- Morph reports candidate tile boundaries as hints, not facts, and includes the
  latency ratio that triggered the candidate.
- A slope change as working-set size grows can suggest a cache or SRAM boundary.
- A severe non-multiple penalty can suggest alignment, padding, or kernel-selection effects.
- Backend/compiler effects should be named explicitly instead of attributed directly to hardware.

## First Useful Public Demo

Run the same boundary sweep on:

- Mac M-series CPU and MLX/Metal backend.
- RTX CUDA backend.
- Qualcomm ONNX Runtime or QNN backend.

Then publish:

- Raw JSONL results.
- System metadata.
- Heatmaps.
- Conservative interpretation notes.
