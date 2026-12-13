# Split the device batch into mb0/mb1 and interleave one microbatch's EP token dispatch/combine with the other's attention and expert compute in 8 stages (`dual-microbatch-comm-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 4

Also known as: Prefill alternates two micro-batches; decode splits attention into two stages for a 5-stage pipeline that hides communication / Split the batch into two micro-batches and hide one side's all-to-all behind the other's compute (prefill also splits prompts to equalize attention load; decode returns SMs after issuing RDMA) / Split the device batch into 2 microbatches and stagger them across 8 stages to hide EP dispatch/combine behind the other microbatch's compute / Split the device batch into mb0/mb1 and interleave one microbatch's EP token dispatch/combine with the other's attention/expert compute over 8 stages; stage regions auto-partitioned via jaxpr tracing

## Cases

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- Evidence: [docs/guides/optimization/batch_split.md · enable_batch_split](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/optimization/batch_split.md), [src/maxtext/layers/batch_split.py · batch-split custom_vjp scan](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/src/maxtext/layers/batch_split.py)
- Use in training: For stages with communication dependencies, split the batch in two and ping-pong to overlap comm and compute (single-device DualPipe).
- Pitfalls: Splits only the batch axis (not sequence); off by default.
- Pitfalls: Pays off most with small per-device batch (1-2).

### [deepseek-ai/open-infra-index](../../analyses/deepseek-ai__open-infra-index.md)

- Evidence: [202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md · Computation-Communication Overlapping](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- Use in training: If stage lengths are unbalanced, split stages further to balance the pipeline.

### [deepseek-ai/profile-data](../../analyses/deepseek-ai__profile-data.md)

- Evidence: [README.md · Prefilling / Decoding](https://github.com/deepseek-ai/profile-data/blob/449602428a1b023acb8a505d4f34fef536535db6/README.md), [prefill.json · trace](https://github.com/deepseek-ai/profile-data/blob/449602428a1b023acb8a505d4f34fef536535db6/prefill.json)
- Use in training: In MoE/distributed training, hide communication behind another micro-batch's compute. Check overlap in traces.
- Pitfalls: Overlap breaks if the two micro-batches have different compute; split to balance attention load.

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md · 8-phase schedule](https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md)
- Effect: claim: DeepSeek-V3 671B 64 TPU7x -12.6% step; 1024 chips -23.5%; source: https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md; conditions: pdbs=1~2
- Use in training: Hide MoE communication

