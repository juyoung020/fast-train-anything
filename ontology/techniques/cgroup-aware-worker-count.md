# Worker count from the smaller of cgroup v2 cpu.max / v1 cfs_quota, shares and sched_getaffinity instead of os.cpu_count (`cgroup-aware-worker-count`)

- Category: `thread-sync-reduction`
- Bottleneck: `thread-oversubscription`
- Repositories: 1

Also known as: Set the worker count to the smaller of cgroup v2 cpu.max / v1 cfs_quota and shares and sched_getaffinity instead of os.cpu_count, with 1 for fractional K8s cores and a cap of 56 on Windows

## Cases

### [pylint-dev/pylint](../../analyses/pylint-dev__pylint.md)

- Evidence: [pylint/lint/run.py · _cpu_count / _query_cpu / _query_cpu_cgroupv2 / _query_cpu_cgroupsv1 / _query_cpu_handle_k8s_pods](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/run.py)
- Use in training: In container and cluster training, set data-loader and environment worker counts by the allocated CPU (cgroup quota and affinity) to prevent oversubscription
- Pitfalls: The Windows cap of 56 avoids CPython issue 94242 (ProcessPoolExecutor 61-handle limit)

```
if sched_getaffinity:
    cpu_count = len(sched_getaffinity(0))
...
if sys.platform == "win32":
    cpu_count = min(cpu_count, 56)
if cpu_share is not None:
    return min(cpu_share, cpu_count)
```

