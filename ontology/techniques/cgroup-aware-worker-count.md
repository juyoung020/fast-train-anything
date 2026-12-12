# 작업자 수를 os.cpu_count 대신 cgroup v2 cpu.max / v1 cfs_quota·shares 와 sched_getaffinity 중 작은… (`cgroup-aware-worker-count`)

- 분류: `thread-sync-reduction`
- 병목: `thread-oversubscription`
- 사용 저장소: 1개

다른 이름: 작업자 수를 os.cpu_count 대신 cgroup v2 cpu.max / v1 cfs_quota·shares 와 sched_getaffinity 중 작은 값으로, K8s 소수 코어는 1, Windows 는 56 상한

## 사례

### [pylint-dev/pylint](../../analyses/pylint-dev__pylint.md)

- 근거: [pylint/lint/run.py · _cpu_count / _query_cpu / _query_cpu_cgroupv2 / _query_cpu_cgroupsv1 / _query_cpu_handle_k8s_pods](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/run.py)
- 학습에 쓰는 법: 컨테이너·클러스터 학습에서 데이터로더·환경 작업자 수를 할당 CPU(cgroup 할당량·affinity) 기준으로 잡아 과다 구독 방지
- 함정: Windows 56 상한은 CPython 이슈 94242(ProcessPoolExecutor 61 핸들 제한) 회피

```
if sched_getaffinity:
    cpu_count = len(sched_getaffinity(0))
...
if sys.platform == "win32":
    cpu_count = min(cpu_count, 56)
if cpu_share is not None:
    return min(cpu_share, cpu_count)
```

