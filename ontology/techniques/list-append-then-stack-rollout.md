# Accumulate rollout outputs with per-step list append and one final stack instead of tensor cat (O(T^2) copies) (`list-append-then-stack-rollout`)

- Category: `memory-layout`
- Bottleneck: `algorithmic-complexity`, `memory-roundtrip`
- Repositories: 1

Also known as: Accumulate rollout outputs by per-step list append and a single stack at the end instead of tensor cat (O(T^2) copies)

## Cases

### [pnnl/neuromancer](../../analyses/pnnl__neuromancer.md)

- Evidence: [src/neuromancer/system.py · RolloutBuffers](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/system.py)
- Use in training: In differentiable rollouts (BPTT, DPC), switch time-axis accumulation to list + stack to remove quadratic copying in the horizon length.
- Pitfalls: The read semantics are matched exactly to the old cat approach with index offsets (origin, offsets)
- Pitfalls: The old System.cat method remains

```
appending to a list is O(1), while concatenating onto a 3-d tensor reallocates and copies
every step accumulated so far. `collapse` stacks the buffers back into 3-d tensors once,
at the end.
...
stacked = {k: torch.stack(self.steps[k], dim=1) for k in self.written}
```

