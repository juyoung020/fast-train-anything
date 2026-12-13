# Compute logit entropy in [chunk, vocab] pieces; during training checkpoint and recompute only the entropy (`chunked-entropy-recompute`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`
- Repositories: 1

Also known as: Compute logit entropy per [chunk, vocab] and recompute-checkpoint only the entropy during training

## Cases

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [docs/perf/perf_tuning.rst · Memory optimization for entropy calculation from logits](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- Use in training: In RL with an entropy bonus or monitoring, bound the logit-size peak by the chunk size
- Pitfalls: Full computation memory ~ [bsz*seq, vocab] x (4+2+1) bytes
- Pitfalls: Regular gradient checkpointing does not apply to the entropy computation -> entropy_checkpointing separately

