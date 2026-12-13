# Take log2(row length) as a template arg to fix WARP_ITERATIONS, WARP_BATCH and vector width at compile time and keep the whole row in warp registers (`register-resident-row-softmax`)

- Category: `registers-occupancy`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Take log2(row length) as a template arg so WARP_ITERATIONS, WARP_BATCH and vector width are compile-time constants; hold the whole row in a warp register array to do scale, mask, max, sum and normalize in one read

## Cases

### [EleutherAI/gpt-neox](../../analyses/EleutherAI__gpt-neox.md)

- Evidence: [megatron/fused_kernels/scaled_upper_triang_masked_softmax.h · scaled_upper_triang_masked_softmax_warp_forward<input_t, output_t, acc_t, log2_elements>](https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/fused_kernels/scaled_upper_triang_masked_softmax.h)
- Use in training: For small fixed-length row reductions (action-logit softmax, small attention), use a warp-per-row kernel holding the row in registers.
- Pitfalls: one kernel instance per row-length cap (2048 etc.) — long rows spill registers.
- Pitfalls: for short rows one warp handles 2 rows (WARP_BATCH=2) to cut idle lanes.
- Pitfalls: elements outside the causal mask are not loaded but filled with -inf (local_seq bound).

```
constexpr int next_power_of_two = 1 << log2_elements;
constexpr int WARP_ITERATIONS = next_power_of_two / WARP_SIZE;
constexpr int WARP_BATCH = (next_power_of_two <= 128) ? 2 : 1;
constexpr int ELEMENTS_PER_LDG_STG = (WARP_ITERATIONS < 4) ? 1 : 4;
acc_t elements[WARP_BATCH][WARP_ITERATIONS];   // whole row in registers
copy_vector<input_t, ELEMENTS_PER_LDG_STG>(temp_data, src + ...);
```

