# rubenCodeforges/ardudeck
- A multi-firmware (ArduPilot, PX4, Betaflight, iNav) Electron ground station. relevance: none.
- One technique to note: `apps/desktop/src/main/log-worker.ts`: flight-log parsing is moved out to worker_threads and turned into per-field Float64Array columns, returned with zero copy via `postMessage(..., transfer)` (worker-columnar-transfer, new).
- Source: https://github.com/rubenCodeforges/ardudeck/blob/f3f5f2d8f06dacfc1fdd9b1228f70408eaf0c3a5/apps/desktop/src/main/log-worker.ts
