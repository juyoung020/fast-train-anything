# mdolab/OpenAeroStruct

- Commit `011f43c8`, Python (OpenMDAO), Apache-2.0, 291 stars. Gradient-based aeroelastic design optimization with VLM + beam FEM.
- relevance: partial: a textbook of adjoint and sparse-Jacobian design for differentiable simulation.

## Speed claims
None.

## Techniques
### 1. Factorization reuse + adjoint (`factor-apply-split`, `implicit-adjoint-component`)
```python
def solve_nonlinear(self, inputs, outputs):
    self.lu = lu_factor(inputs["mtx"])
    outputs["circulations"] = lu_solve(self.lu, inputs["rhs"])
def solve_linear(self, d_outputs, d_residuals, mode):
    if mode == "fwd": ... lu_solve(self.lu, ..., trans=0)
    else:             ... lu_solve(self.lu, ..., trans=1)
```
- The structure goes from `fem.py` to `splu(K)` (sparse CSC). Analytic partial derivatives of the residual R = AΓ − rhs.

### 2. Declaring sparse partial derivatives in advance (`analytic-sparse-partials`)
- `eval_mtx.py`: after computing rows/cols, duplicate indices are removed and symmetric-wing y is flipped. `fem.py`: ny×12×12 block stiffness, `vec_size` multiple right-hand-side batch.

### 3. Complex step only for scalars (`complex-step-derivative`)
- `declare_partials(..., "alpha", method="cs")`: comment "alpha is just a scalar".

### 4. einsum Biot-Savart (`einsum-vectorized-biot-savart`)

## Verification
- All components `check_partials(method="cs", step=1e-40)` + `assert_check_partials(rtol=1e-6)`.

## Anti-patterns
- `lu_factor` is called again in `linearize`: duplicate factorization of the same matrix.

## Use in training
- In design and control learning based on differentiable simulation (aeroelasticity, VLM), do not unroll the solve and backpropagate; use an implicit adjoint.

## Sources
- https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/solve_matrix.py
- https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/structures/fem.py
- https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py
- https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/tests/aerodynamics_tests/test_eval_mtx.py
