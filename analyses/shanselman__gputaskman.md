# shanselman/gputaskman

## Overview
A cross-platform GPU task manager (Python). With NVML, AMD SMI, DXGI, PDH, DRM and Ascend collectors it gives per-process VRAM and activity and a breakdown of LLM-process memory (weights/KV/compute). A **diagnostic tool**, not training acceleration itself.

## Speed claims
None.

## Techniques
1. **Per-process VRAM attribution**: `collector.py` (scan_budget, avoiding the 60 ms per device sweep of devices NVML does not support), `nvml.py::sample`, `pdh.py`, `drm.py`.
2. **KV-cache estimation**: `llm.py`: `KV_TYPE_BYTES` (f16=2, q8_0=34/32 ...), KV per token × n_ctx, runtime log `buffer size` takes priority.
3. **Record, replay and compare**: `record.py`, `replay.py`, `compare.py`, `diff.py`.

## Anti-patterns
- A full scan on every refresh, and polling that prevents idle unloading (#141).

## Sources
- https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/llm.py
- https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/collector.py
- https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/nvml.py
