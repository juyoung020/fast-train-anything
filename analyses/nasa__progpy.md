# nasa/progpy — prognostics (remaining useful life) framework (relevance: partial)

## Overview
Simulates physical models (batteries, pumps, valves, etc.) up to an event threshold (`simulate_to_threshold`). On top are Kalman and particle filters, Monte Carlo and unscented-transform prediction, and DMD, LSTM and PCE surrogates. No speed numbers.

## Techniques
1. **Lazy postprocessing** (`sim_result.py::LazySimResult`): only the state is stored during simulation. Outputs and event states are computed with `fcn(x)` on access and cached.
2. **Decoupled save interval**: recorded only at `save_freq` and `save_pts`. Independent of the integration dt.
3. **Accumulation without copies**: `extend(..., _copy=False)`.
4. **dict API over arrays** (`DictLikeMatrixWrapper`): accessible by key, but operations such as noise are applied to `.matrix` as vectors.
5. **DMD surrogate** (`data_models/dmd.py`): fits A with `pinv` to make a linear surrogate.

## Anti-patterns
- The default Monte Carlo prediction path runs a Python while loop per sample and does `deepcopy(params)` (`predictors/monte_carlo.py`).

## Use in training
- For rollout logs and metric transformation, accumulate only the raw state and compute when needed.
- Reduce the recording interval to what training needs.
- Vectorize MC rollouts along the sample axis.
- Replace expensive models with linear surrogates such as DMD.

## Sources
- https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/sim_result.py
- https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/predictors/monte_carlo.py
- https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/prognostics_model.py
- https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/data_models/dmd.py
