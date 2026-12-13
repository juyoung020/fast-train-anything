# Estimate cycles per candidate tile/cluster from L1/L2 bytes moved and wave efficiency, pick the minimum (tuning without measurement) (`analytic-tile-cost-model`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `load-imbalance`, `tail-latency`
- Repositories: 1

Also known as: Estimate cycles per candidate tile/cluster from L1/L2 bytes moved and wave efficiency and pick the minimum (measurement-free tuning)

## Cases

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- Evidence: [csrc/jit_kernels/heuristics/sm90.hpp · get_layout_info / compare](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/sm90.hpp), [csrc/jit_kernels/heuristics/common.hpp · get_best_config](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/heuristics/common.hpp)
- Use in training: In training with constantly changing shapes (MoE token counts), choose configs instantly via an analytic model instead of measured tuning each time
- Pitfalls: HBM bandwidth and total FLOPs are invariant across configs so excluded from the model — only variable L1/L2 modeled (comment)
- Pitfalls: Print chosen configs with DG_PRINT_CONFIGS=1 to check

```
const auto num_waves = ceil_div(num_blocks, desc.num_sms);
int64_t num_bytes_l2_ab = expected_k * (block_m / cluster_n + block_n / cluster_m) * elem_size_ab;
int64_t num_l2_cycles = (num_bytes_l2_ab + num_bytes_l1_l2_cd) * num_blocks / l2_bandwidth_per_cycle;
float wave_efficiency = float(num_blocks) / (num_waves * desc.num_sms);
int64_t num_cycles = std::max(num_l1_cycles, num_l2_cycles) / wave_efficiency;
if (cluster_n * cluster_m > 1 and num_waves <= 1) num_cycles = INT64_MAX;   // multicast off for 1 wave
```

