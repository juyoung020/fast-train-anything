# First N QAT steps gather activation stats into a momentum moving-average buffer, then initialize learnable scale parameters in place (`runtime-stats-to-parameter-scale`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: For the first N QAT steps collect activation statistics in a momentum moving-average buffer and, after N steps, initialize in place into the learnable scale parameter

## Cases

### [Xilinx/brevitas](../../analyses/Xilinx__brevitas.md)

- Evidence: [src/brevitas/core/scaling/standalone.py · ParameterFromRuntimeStatsScaling.training_forward](https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/scaling/standalone.py)
- Use in training: A technique to prevent initial divergence by setting the initial scale from data at QAT start, together with a learned scale (LSQ)
- Pitfalls: The counter is a Python int attribute, so the branch in a TorchScript/compiled graph may cause recompilation (inferred)
- Pitfalls: The scale is not learned during statistics collection - do not make the collection step count too long
- Pitfalls: stats = stats + 0. * self.value makes the parameter gradient 0 even during collection, avoiding DDP find_unused_parameters=True (graph traversal cost every step)

```
if self.counter < self.collect_stats_steps:
    ... new_counter = self.counter + 1
    if self.counter == 0: inplace_tensor_mul(self.buffer, clamped_stats.detach())
    else: inplace_momentum_update(self.buffer, clamped_stats.detach(), self.momentum, ...)
elif self.counter == self.collect_stats_steps:
    self.init_scale()   # internally inplace_tensor_mul(self.value.detach(), self.buffer)
```

