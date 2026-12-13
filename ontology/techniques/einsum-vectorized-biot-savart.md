# Compute the Biot-Savart influence matrix in bulk with einsum and broadcasting (`einsum-vectorized-biot-savart`)

- Category: `vectorization`
- Bottleneck: `python-overhead`
- Repositories: 1

## Cases

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- Evidence: [openaerostruct/aerodynamics/eval_mtx.py · _compute_finite_vortex / _compute_semi_infinite_vortex / EvalVelMtx.compute](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py)
- Use in training: Remove numpy overhead with (evaluation points x panels x 3) tensor ops instead of a Python double loop - easy to port to GPU (JAX) too.

