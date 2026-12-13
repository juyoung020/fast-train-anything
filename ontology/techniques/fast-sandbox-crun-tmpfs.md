# Start code-reward sandboxes in 0.04s with crun, precreated cgroups, and tmpfs overlays (`fast-sandbox-crun-tmpfs`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Start a code-reward sandbox in 0.04s with crun, pre-created cgroups and a tmpfs overlay

## Cases

### [ref/moonshot](../../analyses/ref__moonshot.md)

- Evidence: [https://arxiv.org/abs/2501.12599 · Code Sandbox](https://arxiv.org/abs/2501.12599)
- Effect: claim: Startup 0.12 -> 0.04s, containers per second 27 -> 120 (16 cores); source: https://arxiv.org/abs/2501.12599; conditions: vs Docker
- Use in training: Keep code-RL reward computation from blocking rollouts.

