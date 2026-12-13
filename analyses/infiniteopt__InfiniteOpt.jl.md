# infiniteopt/InfiniteOpt.jl (relevance: partial)

## Overview
Models infinite-dimensional optimization (variables and constraints across time, space and uncertainty parameters) on JuMP. It is turned into a finite NLP by support-point-based transcription (`src/TranscriptionOpt`), and integrals and expectations are expanded by quadrature in `MeasureToolbox`. No speed numbers.

## Techniques
1. **Persistent backend + parameter updates**: parameters and parameter functions become `MOI.Parameter` variables (`transcribe.jl::transcribe_parameter_functions!`). On re-solve only `set_parameter_value` is changed and the model and solver are not rebuilt. If no updates are needed, constants are baked in with `update_parameter_functions=false` to shrink the model.
2. **Warm start from the previous solution** (`backends.jl::warmstart_backend_start_values`): must be called before modifying the model.
3. **ExaModels / MadNLPGPU**: pass the structure where the same expression repeats at each support point to ExaModels to reduce model creation and AD time, and solve on a CUDA GPU (`docs/src/tutorials/resolves.md`).
4. **Preallocation at transcription**: `sizehint!`, `undef` array, `@inbounds`.

## Use in training
- Build MPC and trajectory optimization inside a training loop only once. Keep the initial state and goal as parameters and warm start from the previous solution.
- If there is a discretization-repetition structure, use a structure-aware modeler (ExaModels and the like) to reduce AD cost.

## Sources
- https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/TranscriptionOpt/transcribe.jl
- https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/backends.jl
- https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/docs/src/tutorials/resolves.md
