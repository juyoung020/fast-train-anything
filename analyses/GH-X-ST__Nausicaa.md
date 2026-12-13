# GH-X-ST/Nausicaa analysis

- Commit 78e75e8d1c710569ac5aff081053e34d57f5d45a / 8 stars / MIT / relevance: partial

## Overview
Imperial master's research: a small glider passes through uncertain indoor thermals by choosing verified short maneuver primitives every 0.10 s. Python 3.12 + MATLAB. Strip-theory dynamics (`flight_dynamics.py`), LQR primitives, GP wind field.

## Techniques
1. **Chunked, resumable, checksummed archive** (`dense_archive_*`).
2. **Memory-aware worker count** (`worker_count_decision`): CPU count, memory per worker, cap, and the reason are recorded.
3. **Fidelity ladder** W0~W3 (`env_surrogate.py`, wind-field loading cached with lru_cache).
4. **Finite-difference step ladder** (`solve_step_size.py`).
5. Config contract check: error if the rollout dt is not 0.020 s.

## Use in training
Bulk scenario-evaluation archives resume with chunks + hashes, parallel workers are sized by memory budget, and environment fidelity is a ladder.

## Sources
- https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/dense_archive_runtime.py
- https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/04_Scenarios/env_surrogate.py
- https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/02_Glider_Design/F_analysis/solve_step_size.py
- https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/prim_roll.py
