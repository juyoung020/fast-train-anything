# Disk cache and invalidation of benchmark metrics via SHA-256 fingerprints of normalized config and paths (`fingerprint-metrics-cache`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Disk cache and invalidation of benchmark metrics keyed by a SHA-256 fingerprint of normalized config and paths

## Cases

### [NVIDIA/physicsnemo-cfd](../../analyses/NVIDIA__physicsnemo-cfd.md)

- Evidence: [physicsnemo/cfd/evaluation/benchmarks/metrics_cache.py · metrics_cache_fingerprint, _canonical_fingerprint_path, _stable_json](https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/benchmarks/metrics_cache.py)
- Use in training: Cache evaluation metrics by config fingerprint to skip re-evaluating the same checkpoint.
- Pitfalls: The local Hub cache path is blanked out of the fingerprint so cache keys match across machines

