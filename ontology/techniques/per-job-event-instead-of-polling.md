# N 개 대기 스레드가 큐 락을 잡고 완료 여부를 폴링하던 것을 작업별 threading.Event.wait() 로 바꿔 락 획득 자체를 없앰 (`per-job-event-instead-of-polling`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [idaholab/raven](../../analyses/idaholab__raven.md)

- 근거: [ravenframework/JobHandler.py · JobHandler.__jobEvents](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/JobHandler.py)
- 효과: claim: N≈100 스레드에서 영구 정지(hang) 제거; source: ravenframework/JobHandler.py; conditions: EnsembleModel parallelStrategy 2
- 학습에 쓰는 법: 평가 워커 수십 개가 공유 큐 락을 폴링하면 스케줄러 스레드가 굶는다 — 완료 신호를 Event/condition 으로 바꿔 대기 경로의 락을 없앤다.
- 함정: Event 는 pickle 불가 — __getstate__ 에서 제외
- 함정: getFinished·terminateAll 에서 Event 정리 필요

```
#   each call isThisJobFinished() in a busy-wait loop.  Every call
#   acquires __queueLock, and when N is large (e.g. 100) the resulting
#   lock contention can starve the single polling thread in startLoop(),
#   preventing it from running cleanJobQueue().  Jobs then never
#   transition from __running to __finished, causing a permanent hang.
#   Each job gets a threading.Event created in reAddJob().  Waiting
#   threads call event.wait() instead of polling isThisJobFinished(),
```

