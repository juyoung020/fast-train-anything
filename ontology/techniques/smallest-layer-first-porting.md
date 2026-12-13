# Port to GPU from the least invasive layer: accelerated mode, then native libraries, then hand kernels; optimize GPU-native framework code within that (`smallest-layer-first-porting`)

- Category: `diagnose`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: Port to GPU starting from the least invasive layer (accelerated mode → native library → hand kernel); optimize GPU-native framework code within it

## Cases

### [K-Dense-AI/scientific-agent-skills](../../analyses/K-Dense-AI__scientific-agent-skills.md)

- Evidence: [skills/optimize-for-gpu/SKILL.md · Choose the Smallest Suitable Layer / 3. Try the least disruptive implementation](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/SKILL.md), [skills/optimize-for-gpu/references/decision_framework.md · (per-library judgment)](https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/references/decision_framework.md)
- Use in training: Accelerate training pipelines starting with in-framework optimization (removing host round trips, compilation, batching); custom kernels last
- Pitfalls: explicitly says not to use fixed row-count thresholds as suitability evidence but to measure with real shapes and hardware

```
Do not move code out of PyTorch, JAX, TensorFlow, or another GPU-native framework merely to use
one of these libraries. First remove CPU round trips and use the framework's compiler, profiler,
mixed-precision, and batching facilities.
```

