# Calling thread handles cheap work first and starts workers only if not done within headMs (150 ms); workers take the expensive end (`head-start-before-workers`)

- Category: `scheduling-batching`
- Bottleneck: `launch-overhead`, `load-imbalance`, `tail-latency`
- Repositories: 1

Also known as: The calling thread handles cheap tasks first and spawns workers only if not done within headMs (150 ms); then workers come from the expensive end and the calling thread from the cheap end until they meet

## Cases

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- Evidence: [src/mesh/pool.ts · poolTuning.headMs=150 / run (cost[i] = session.faceCost, order sorted descending, while (... performance.now() - t0 >= poolTuning.headMs) meshHere(order[tail--]))](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts)
- Use in training: For rollout/eval worker pools too, finish small jobs on the main thread and wake workers only for big ones to hide startup cost. Handing out expensive jobs first cuts tail latency.
- Pitfalls: Workers re-read the model and recompile the mesher, so they start cold. Models under 1 second gain nothing from workers (comment)
- Pitfalls: If the cost estimate (faceCost) is wrong, the meeting point becomes unbalanced

```
const order = Array.from({ length: nF }, (_, i) => i).sort((a, b) => (cost[b]! - cost[a]!) || (a - b));
while (tail >= 0 && !(this.usable() && performance.now() - t0 >= poolTuning.headMs)) meshHere(order[tail--]!);
```

