# peterdsharpe/NeuralFoil

- Commit `98779410`, Python/NumPy, MIT, 520 stars. An MLP airfoil surrogate replacing XFoil.
- relevance: core: a textbook of "replacing an iterative solve with a learned approximation", and a model of same-accuracy speed comparison.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| ~30x (single), ~1000x (multi-point) vs XFoil, same accuracy | README | CPU not stated |
| large: 1.3 ms per run, 2.34 s per 100k runs; XFoil 73 ms, 42 min | README table | 100k angles of attack vectorized |
| Normalized | — | large about 42.7k cases/s vs XFoil about 40 cases/s (≈1077x) |

## Techniques
### 1. Replacing with a learned surrogate (`neural-surrogate-solver-replacement`, `numpy-inference-no-framework`)
```python
x = nn_params[f"net.{i}.weight"] @ x + np.reshape(nn_params[f"net.{i}.bias"], (-1, 1))
x = np.swish(x)   # except the last layer
```
- No non-convergence, C∞ continuous, batched as an (input × case) matrix multiplication.

### 2. Symmetry-averaged inference (`symmetry-averaged-inference`)
- Feed in the input with upper and lower CST swapped and signs flipped once more, and map the output back to `(y + y_unflipped)/2`. Symmetric accuracy instead of 2x inference.

### 3. Out-of-distribution confidence (`ood-confidence-mahalanobis`)
- After a Mahalanobis-distance correction of the confidence logit, apply a sigmoid → `analysis_confidence`.

### 4. Model-size ladder + same-accuracy benchmark (`model-size-ladder`, `matched-accuracy-benchmark`)
- 8 sizes (xxsmall~xxxlarge). `studies/speed_vs_xfoil_at_constant_accuracy/` sweeps together with the XFoil resolution.

## Verification
- `tests/test_invariants.py`: CL and CM < 1e-14 for a symmetric airfoil at 0°, the mirror identity. Golden values, robustness.

## Anti-patterns
- The README itself: if accuracy is ignored, the speedup is free (coarse grid).

## Use in training
- Flight RL environments where aerodynamic-coefficient computation is the bottleneck: run the surrogate MLP as a GPU batched matrix multiplication, monitor out-of-distribution states with the confidence, and guarantee physical invariants with symmetry averaging.

## Sources
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/README.md
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/benchmarking/speed_benchmark.py
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/tests/test_invariants.py
- https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/studies/speed_vs_xfoil_at_constant_accuracy/plot.py
