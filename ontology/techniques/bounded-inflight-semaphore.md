# 진행 중 작업 수를 세마포어로 상한(기본 2x워커) — 메모리 폭주와 큐 대기 방지 (`bounded-inflight-semaphore`)

- 분류: `thread-sync-reduction`
- 병목: `memory-capacity`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- 근거: [torchdata/nodes/map.py · BoundedSemaphore(_max_tasks)](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/map.py), [torchdata/nodes/pin_memory.py · _pin_memory_loop(semaphore)](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/pin_memory.py)
- 학습에 쓰는 법: 비동기 env 스텝·데이터 작업 발행 수를 상한으로 묶어 메모리와 지연을 안정시킨다

