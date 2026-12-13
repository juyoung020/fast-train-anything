# SQLite (WAL) persistent cache shared across processes and resumable after restart, Manager DictProxy sharing (`persistent-shared-eval-store`)

- Category: `data-pipeline`
- Bottleneck: `communication`, `wallclock-eval-cost`
- Repositories: 1

Also known as: SQLite (WAL) persistent cache for cross-process sharing and resume after restart; Manager DictProxy sharing

## Cases

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- Evidence: [src/gradient_free_optimizers/_storage/_sqlite.py · SQLiteStorage](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_storage/_sqlite.py), [src/gradient_free_optimizers/_memory.py · CachedObjectiveAdapter.memory (DictProxy)](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py)
- Use in training: Multiple HPO workers on the same host share evaluation results via SQLite and resume after interruption.
- Pitfalls: File locking is unreliable on NFS/SMB, causing silent corruption (stated in docs)

```
Stores evaluation results in a local SQLite database with WAL journaling
for concurrent read access. Suitable for single-machine persistence and
multi-process sharing
Not recommended for network filesystems (NFS, SMB).
```

