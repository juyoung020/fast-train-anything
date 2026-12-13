# At inference capture all reverse diffusion steps (including RNG and context embeddings) in one graph (`whole-sampling-loop-graph`)

- Category: `launch-sync`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: Capture all reverse-diffusion steps at inference (including random numbers and context embeddings) as one graph

## Cases

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/models/diffusion/model.py · ContextTrajectoryDiffusionModel.sample (use_cuda_graph)](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py)
- Use in training: When calling a diffusion policy or an iterative-refinement/multi-step rollout inference from a rollout loop, replay the whole loop as one graph.
- Pitfalls: If sampling settings (batch, step count, return_chain) change, it must be recaptured with _reset_cuda_graph
- Pitfalls: The result comes out in the static trajectory_buffer, so it must be copied before the next replay

```
if self.graph is None:
    for _ in range(5):                 # warmup
        x, chain = _sample(self.context_buffer)
    self.graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(self.graph):
        x, chain = _sample(self.context_buffer)
        self.trajectory_buffer.copy_(x)
else:
    self.graph.replay()
```

