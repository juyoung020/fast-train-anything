# Constrained MLP search, depth first then width; only sizes passing 1-CPU-thread p99<50 ms, max<100 ms are candidates, evaluated on held-out seeds (`latency-gated-model-size-search`)

- Category: `hyperparameter-optimization`
- Bottleneck: `tail-latency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Constrained search of MLP depth first then width; only sizes passing 1 CPU thread p99<50 ms and max<100 ms are candidates, evaluated on held-out seeds

## Cases

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/MLP_SIZE_SEARCH.md · bounded depth-then-width search](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/MLP_SIZE_SEARCH.md)
- Use in training: For competitions/real-time control with inference time limits, apply a latency gate first and search sizes within it.
- Pitfalls: seeds 0/1/2 x 800 iterations; 384 width added only conditionally

