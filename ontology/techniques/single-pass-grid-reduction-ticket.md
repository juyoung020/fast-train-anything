# Each block writes a partial sum -> __threadfence -> atomicInc ticket so only the last block sums; no second kernel or host sync (`single-pass-grid-reduction-ticket`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Each block writes a partial sum -> __threadfence -> atomicInc ticket so only the last block does the final sum - no second kernel launch or host sync

## Cases

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- Evidence: [cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh · reduceSinglePass](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh)
- Use in training: Finish gradient-norm and loss sums in one kernel to reduce launches and syncs
- Pitfalls: Without __threadfence the last block may not see other blocks' partial sums
- Pitfalls: The last block must reset the counter to 0 for the next run to work

```
__threadfence();
unsigned int ticket = atomicInc(&retirementCount, gridDim.x);
amLast = (ticket == gridDim.x - 1);
...
if (amLast) { /* reduce all partial sums */ retirementCount = 0; }
```

