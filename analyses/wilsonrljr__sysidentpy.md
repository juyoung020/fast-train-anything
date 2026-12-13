# wilsonrljr/sysidentpy

## Overview
NARMAX system identification (FROLS, AOLS, etc.). Array API dispatch runs NumPy/PyTorch/CuPy with the same code. relevance: partial.

## Speed claims (docs/en/user-guide/how-to/array-api-benchmark.md, RTX 3080 Ti)
| Configuration | NumPy | PyTorch CPU | PyTorch CUDA | CuPy |
|---|---|---|---|---|
| FROLS fit n=1,000 | 6.25 s | 4.32 s | 1.73 s (3.61x) | 2.07 s |
| FROLS fit n=25,000 | 166.34 s | 103.07 s | 4.39 s (37.9x) | 5.50 s (30.2x) |
| AOLS fit n=25,000 | 10.36 s | 3.82 s | 1.55 s | - |
- NumPy dispatch overhead averages -1.5% (noise). predict is ~0.06 s regardless of backend.

## Techniques
1. **Array API backend dispatch** (`sysidentpy/_lib/_array_api.py`, `config_context`).
2. **CPU fallback for recursive prediction** (`narmax_base.py::_predict_on_cpu`): the y[t]←y[t-1] loop is dominated by GPU launch overhead → move it to the CPU all at once, run, and return to the original device. 1-step is native.
3. **Speed + equivalence in one document**: maximum difference between backends ≤1.11e-15, dev build = PyPI v0.8.0.

## Anti-patterns
Host extraction `int(_to_numpy(xp.argmax(...)))` on every iteration of the ERR loop: estimated one synchronization per iteration on GPU. FROLS (200 s) vs AOLS (10 s): the effect of algorithm choice is as large as the backend.

## Sources
- https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/docs/en/user-guide/how-to/array-api-benchmark.md
- https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/narmax_base.py
- https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/_lib/_array_api.py
- https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/model_structure_selection/ofr_base.py
