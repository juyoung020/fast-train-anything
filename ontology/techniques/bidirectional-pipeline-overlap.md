# Feed micro-batches from both ends so one rank runs forward and backward chunks together (overlapped_forward_backward), overlapping compute and communication (`bidirectional-pipeline-overlap`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `load-imbalance`
- Repositories: 1

Also known as: Feed microbatches from both ends so one rank runs a forward chunk and a backward chunk simultaneously (overlapped_forward_backward), overlapping compute and communication

## Cases

### [deepseek-ai/DualPipe](../../analyses/deepseek-ai__DualPipe.md)

- Evidence: [dualpipe/dualpipev.py · DualPipeV.step (Step 1~8), _forward_backward_compute_chunk](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py)
- Effect: claim: Bubble 1F1B (PP-1)(F+B) → DualPipe (PP/2-1)(F&B+B-3W), 2x params, PP+1 activations; source: README.md; conditions: Same PP stage count
- Use in training: In models with heavy all-to-all like MoE, hide one chunk's communication behind another chunk's compute.
- Pitfalls: Real overlap gains require implementing per-module overlapped_forward_backward yourself (README note).
- Pitfalls: DualPipe doubles parameters; DualPipeV fixes this by halving device count to PP/2.

```
# Step 1: nF0
step_1 = (num_ranks - rank - 1) * 2
# Step 2: nF0F1
step_2 = rank + 1
# Step 3: nB1W1F1 (Use zero bubble)
# Step 4 (Main step): nF0B1F1B0
step_4 = num_chunks - num_ranks * 2 + rank + 1
```

