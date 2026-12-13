# Compute SM and QP counts for communication kernels analytically from topology and traffic (no autotuning) (`analytic-sm-qp-count`)

- Category: `autotuning`
- Bottleneck: `compute-bound`, `developer-time`
- Repositories: 1

Also known as: Analytically compute SM and QP counts for communication kernels from topology and volume (no autotuning)

## Cases

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- Evidence: [csrc/buffers/ep.hpp · num_sms / num_qps / get_theoretical_num_sms](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/buffers/ep.hpp), [README.md · Analytical SM & QP count calculation — no more auto-tuning needed](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)
- Use in training: In comm/compute overlap, model the communication kernel's SM share to guarantee compute-kernel occupancy
- Pitfalls: SMs used by communication reduce SMs for compute (expert GEMM) — README states EP dispatch/combine requires SMs

