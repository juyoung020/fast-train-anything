# PyDMD/PyDMD

## Overview
A collection of DMD variants (1.3k stars). Extracts low-order linear dynamics from time-series snapshots; material for system identification, surrogate dynamics and prior models for model-based RL.

## Speed claims
None.

## Techniques
1. **SVHT rank**: `utils.py::_svht`.
2. **Randomized decomposition**: `compute_rqb` (power_iters, oversampling), `rdmd.py`, compressed DMD `cdmd.py` (uniform/sparse/normal/sample compression matrices).
3. **TLSQ**: `compute_tlsq` removes noise bias.
4. **BOP-DMD**: `bopdmd.py`: the full-data optdmd solution `e_0` warm-starts each bootstrap trial, `parallel_bagging` uses Dask Delayed, failed trials are excluded.
5. **VarPro + LM**: `_variable_projection`, stagnation detection.

## Verification and measurement
- Unit tests (estimated).

## Sources
- https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py
- https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/bopdmd.py
- https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/cdmd.py
