# Count per-thread global/shared memory reads/writes in a simulator and compare with bounds (`memory-access-count-scoring`)

- Category: `measurement`
- Bottleneck: `developer-time`, `memory-bandwidth`
- Repositories: 1

Also known as: Count per-thread global and shared memory reads/writes with the simulator and compare against the upper bound

## Cases

### [srush/GPU-Puzzles](../../analyses/srush__GPU-Puzzles.md)

- Evidence: [lib.py · CudaProblem.score (in_reads, out_writes, shared_reads, shared_writes)](https://github.com/srush/GPU-Puzzles/blob/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb/lib.py)
- Use in training: Even without a GPU, count per-thread HBM accesses of a kernel design to verify the tiling effect in advance
- Pitfalls: Access counts, not run time - coalescing and bank conflicts are not reflected

```
count["out_writes"] += 1 / count["shared_writes"] += 1
count["shared_reads"] += 1 / count["in_reads"] += 1
Score (Max Per Thread):
| Global Reads | Global Writes | Shared Reads | Shared Writes |
```

