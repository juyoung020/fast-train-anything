# astroautomata/SymTorch

## Overview
A library that distills blocks of a PyTorch model (nn.Module or function) into PySR symbolic-regression expressions and swaps them in place. The core is the single `SymbolicModel`. The main purpose is interpretability, but it includes a benchmark script that measures the inference speedup when a small MLP block is replaced with a formula. Relevance partial: it offers an idea of making small learned surrogates inside an environment lightweight by replacing them with closed-form expressions.

## Speed claims table
| Claim | Source | Notes |
|---|---|---|
| (no numbers) | benchmarking/benchmark_symbolicmodel.py | Only a script that prints the time ratio between MLP mode and formula mode; result values are not in the repository |

## Techniques
- **symbolic-distillation-layer-replacement** (new): a forward hook captures block inputs and outputs (`_capture_layer_output`). After finding a formula per output dimension with PySR, `lambdify(vars, expr, "torch")` makes a function that runs directly on the device and `forward` is replaced (`switch_to_symbolic`).
- **auto-compile-reduce-overhead** (new): when switching to formula mode, if CUDA is available the forward is wrapped with `torch.compile(mode="reduce-overhead")`. On failure the original forward is used as is. There is no option to turn it off (left as a TODO in the code).
- **distill-io-cache** (new): calling distill again with the same inputs and parameters reuses the saved inputs and outputs (`_check_cache_hit`).
- **measure-warmup-batch-sync** (reuse): `pinn_timing.py::time_forward_pass` synchronizes only before and after a batch of 100 runs after 10 warm-ups.

## Verification and measurement
- tests/SymbolicModel_tests.py: unit tests of distillation, mode switching and save/load.
- Benchmark: after replacing hidden_layers of an MLP with 3 hidden layers of width 4, run each of the two modes 100 times and compare the averages. Run on one SLURM ampere GPU.

## Anti-patterns
- benchmark_symbolicmodel.py calls cuda.synchronize every iteration, so synchronization cost is mixed into the measurement.
- pinn_timing.py imports a nonexistent `SymbolicMLP` and uses an undefined `MLP_SR`. `__init__` exports only SymbolicModel, so it does not run.
- The formula-mode forward loops in Python for each output dimension and combines with torch.stack. Compilation is enabled only when CUDA is available, so CPU and GPU measurements measure different paths.

## Sources
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/__init__.py
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/benchmarking/benchmark_symbolicmodel.py
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/benchmarking/submit_benchmark.sh
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/case_studies/pinn_demo/pinn_timing.py
- https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/tests/SymbolicModel_tests.py
