# 16 bytes per parameter (bf16 2 + grad 2 + fp32 master 4 + Adam 8 (`preflight-memory-budget`)

- Category: `diagnose`
- Bottleneck: `activation-memory`, `developer-time`, `memory-capacity`
- Repositories: 5

Also known as: Before running, compare (history or model byte size x scenario count) with max_mem and raise an exception immediately on excess - suggesting track reduction or running outside the pool / Check memory and fill budgets before solving and reject oversized problems early / Compute first 16 bytes per parameter (bf16 2 + gradient 2 + fp32 master 4 + Adam 8; 20 with fp32 accumulation) and activations = L·s·b·h·(34+5·a·s/h), then decide parallelism / Compute needed memory per array before allocation, compare with the cap and machine limit, and give a rejection message stating what to change / Theoretically compute parameter, optimizer, and activation memory of the most loaded shard from config (TP/PP/EP, GQA, SwiGLU, MoE)

## Cases

### [alibaba/Pai-Megatron-Patch](../../analyses/alibaba__Pai-Megatron-Patch.md)

- Evidence: [toolkits/auto_configurator/report_theoretical_memory.py · compute_weight_and_optimizer_memory](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/toolkits/auto_configurator/report_theoretical_memory.py)
- Use in training: Filter parallel configs before running to save OOM attempts and restart time.
- Pitfalls: First/last PP stages hold extra embedding/output layers; size by the max shard, not the average

```
num_parameters_on_most_loaded_model_shard = (
    (num_parameters_in_transformer_layers / args.pipeline_model_parallel_size) + embedding_size
) / args.tensor_model_parallel_size
```

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- Evidence: [crates/sqp/src/partitioned.rs · sparse::Symbolic::of(&pattern, budget) / sparse::kkt_fill](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/sqp/src/partitioned.rs)
- Use in training: Precompute memory before running large batches or models so OOM does not happen midway.

### [nasa/fmdtools](../../analyses/nasa__fmdtools.md)

- Evidence: [src/fmdtools/sim/propagate.py · MultiSimulation.check_hist_memory / check_mdl_memory](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py)
- Use in training: Before large parallel rollouts and replay-buffer allocation, compute the total bytes and fail before OOM
- Pitfalls: Based on a get_memory estimate, so Python object overhead can be underestimated (inferred)

```
tot_mem = int(mem_total) * int(nscens)
if tot_mem > self.max_mem:
    raise Exception("Mdlhist has size: " ...
```

### [ref/huggingface](../../analyses/ref__huggingface-ultrascale-playbook.md)

- Evidence: [https://nanotron-ultrascale-playbook.static.hf.space/index.html · Memory usage in Transformers](https://nanotron-ultrascale-playbook.static.hf.space/index.html)
- Effect: claim: Selective recomputation cuts GPT-3 175B activations 70%, compute +2.7%; full recomputation +30-40%; source: https://nanotron-ultrascale-playbook.static.hf.space/index.html; conditions: ''
- Use in training: Fit the global batch in the order max mbs -> DP -> gradient accumulation.
- Pitfalls: Taking TP beyond a node (8->16) drops ~43%, PP ~14%
- Pitfalls: Beyond DP 512 communication cannot be fully hidden

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [crates/lbm/src/memory.rs · POPULATIONS / HEAT / FRAME ... per-cell byte constants](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/memory.rs), [docs/manual/structural/linear-solvers.md · factor's size is computed and checked against a cap before any of its memory is committed](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md)
- Use in training: Precompute GPU memory from environment count, horizon and buffer size and immediately give a 'reduce the environment count to N or fewer' message instead of OOM.
- Pitfalls: Terms that depend on the surface, such as obstacle links, are left out of the count so slightly more is used (the test states the margin).

