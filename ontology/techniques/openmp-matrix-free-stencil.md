# C++ finite-volume A·x (interior + boundary residual) (`openmp-matrix-free-stencil`)

- Category: `cpu-parallel`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Compute the C++ finite-volume A·x (interior + boundary residual) matrix-free with

## Cases

### [nasa/puma](../../analyses/nasa__puma.md)

- Evidence: [cpp/src/utilities/solvers/fv_diffusion/fv_AMatrix.cpp · FV_AMatrix::A_times_X](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/cpp/src/utilities/solvers/fv_diffusion/fv_AMatrix.cpp)
- Use in training: The basic parallel structure for CPU grid sims.

