# 대기열을 캐시 접두사 일치 길이 순(LPM)·DFS 가중치로 정렬해 캐시 적중을 최대화 (`cache-aware-scheduling`)

- 분류: `scheduling-batching`
- 병목: `algorithmic-complexity`, `kv-cache-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/srt/managers/schedule_policies/policy.py · SchedulePolicy (LPM, DFS_WEIGHT)](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/managers/schedule_policies/policy.py)
- 학습에 쓰는 법: 같은 프롬프트의 n 개 샘플을 연달아 스케줄해 퇴출 전에 접두사를 재사용하게 한다
- 함정: 접두사 우선은 공정성(FCFS)을 깨서 꼬리 지연이 생길 수 있다

```
class SchedulePolicy(Enum):
    LPM = "lpm"  # longest prefix match
    DFS_WEIGHT = "dfs-weight"  # depth-first search weighting
```

