# Threaded async pipeline with per-stage concurrency instead of each worker process running the full pipeline; batching at the end (`per-stage-concurrency-pipeline`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`, `serialization`
- Repositories: 1

Also known as: Thread-based async pipeline with per-stage concurrency instead of each worker process running the full pipeline; batching at the very end

## Cases

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- Evidence: [docs/source/migration/paradigm_shift.rst · Concurrency Structure](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/migration/paradigm_shift.rst), [src/spdl/pipeline/_builder.py · PipelineBuilder](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/src/spdl/pipeline/_builder.py)
- Effect: claim: In the illustrated example, batches arrive at the GPU more than 2x as often; source: docs/source/migration/paradigm_shift.rst; conditions: Example figure with stage concurrency 6 and 3 vs 4 processes
- Use in training: Split decode, augmentation and collate into stages and give more concurrency only to expensive stages
- Pitfalls: Stage functions must be thread-safe (HF tokenizers release the GIL but are not thread-safe → use thread-local instances)
- Pitfalls: Throughput depends on whether the function releases the GIL

```
Whereas SPDL parallelizes the pipeline stage-by-stage, using different concurrency.
The concurrency of each stage is configured independently, so an expensive stage
can be given more concurrency than a cheap one.
... Batches reach the GPU more than twice as often in the SPDL pipeline.
```

