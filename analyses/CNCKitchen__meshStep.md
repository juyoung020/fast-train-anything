# CNCKitchen/meshStep

- Commit `42d112de`, pure TypeScript (no WASM), AGPL-3.0. STEP→mesh converter. relevance: partial (worker-pool scheduling and benchmark methodology).

## Speed claims table
| Mode | First file | Same file again | vs OCCT | Source |
|---|--:|--:|--:|---|
| deviation-only (triangle count similar to OCCT) | 24.3 s | 18.3 s | ×0.67 | bench/RESULTS.md |
| default (max edge 1 %, about 7.7x triangles) | 66.0 s | 56.0 s | ×2.09 | bench/RESULTS.md |

## Techniques
- `head-start-before-workers`: the calling thread handles cheap faces alone for 150 ms. If it cannot finish in that time, workers are started and take the expensive faces first, and the two sides meet from opposite ends. The structure hides the cold-worker startup cost.
```ts
const order = Array.from({ length: nF }, (_, i) => i).sort((a, b) => (cost[b]! - cost[a]!) || (a - b));
while (tail >= 0 && !(this.usable() && performance.now() - t0 >= poolTuning.headMs)) meshHere(order[tail--]!);
```
- `shared-prep-once-broadcast`: the common preprocessing (half of the total work) is done once and the result is transferred. For files of 3 M characters or more, workers are started ahead of time to overlap parsing.
- `memory-aware-worker-count`: number of workers is min(cores/2, 6, memory budget ÷ (120 MB + 40 B × character count)).
- `deterministic-ordered-merge`: results are assembled in model order and the trace is replayed to make them exactly equal to the serial result.

## Verification and measurement
- `matched-accuracy-benchmark`: same tolerance, a new process per model, rotating library order. Speed is compared only on models where all libraries succeed, and deviation is measured against the closer of two reference faces. First file and re-conversion are separated, and peak RSS is also recorded.

## Anti-patterns
- Including failed models in the speed comparison makes failed libraries look fast. This repository blocks that with a rule.

## Sources
- https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts
- https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/bench/README.md
- https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/bench/RESULTS.md
