# 병렬 커널 호출마다 스레드 수 = 평가수/GRAIN(10,000) (최소 1, 점 개수 상한) — 작은 호출은 단일 스레드로 집결 비용 회피 (`work-grain-thread-count`)

- 분류: `thread-sync-reduction`
- 병목: `launch-overhead`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- 근거: [pterasoftware/_aerodynamics_functions.py · GRAIN / threads_for_launch](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py), [pterasoftware/_aerodynamics_functions.py · collapsed_velocities_from_ring_vortices (numba.set_num_threads ... finally 복원)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py)
- 학습에 쓰는 법: 환경 수가 작을 때 CPU 스레드 풀 전체를 깨우지 말고 개체수×비용/grain 으로 스레드 수를 정한다(작은 배치는 단일 스레드).
- 함정: 병렬화 축(점)보다 많은 스레드는 일 없이 barrier 비용만 냄 — 점 개수로 상한
- 함정: 사용자가 정한 스레드 마스크를 읽어 존중하고 finally 로 복원

```
# Sized so a thread's share of the work takes several times longer than the cost
# of rallying the thread pool: waking its threads, splitting the work, and waiting for
# the slowest member to finish. ... The grain is expressed as
# work per thread rather than as a core count, so it transfers across machines
GRAIN = 10_000
return min(max(evaluations // GRAIN, 1), max(num_points, 1))
```

