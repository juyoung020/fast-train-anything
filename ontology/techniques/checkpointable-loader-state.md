# 반복자가 get_state/set_state 를 가지며 워커 프로세스에도 상태를 전달해 결정론적 재개 (`checkpointable-loader-state`)

- 분류: `data-pipeline`
- 병목: `correctness-risk`
- 사용 저장소: 2개

다른 이름: 반복자 노드마다 상태 스냅샷(단조 인덱스 버전)을 저장해 데이터 로더를 중간부터 재개 / 반복자가 get_state/set_state 를 가지며 워커 프로세스에도 상태를 전달해 결정론적 재개

## 사례

### [google/grain](../../analyses/google__grain.md)

- 근거: [grain/_src/python/dataset/transformations/process_prefetch.py · set_state_queue / it.get_state()](https://github.com/google/grain/blob/755f33b89d3138132e11642a4a192fbf587c8f08/grain/_src/python/dataset/transformations/process_prefetch.py)
- 학습에 쓰는 법: 데이터 로더 상태를 모델 체크포인트와 같이 저장

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- 근거: [torchdata/nodes/snapshot_store.py · snapshot_store](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/snapshot_store.py), [torchdata/nodes/pin_memory.py · snapshot_frequency / MonotonicIndex](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/pin_memory.py)
- 학습에 쓰는 법: 긴 학습 중단·재개 시 데이터 위치까지 복원
- 함정: 스냅샷 빈도(snapshot_frequency)가 높으면 비용, 낮으면 재개 시 재처리 표본 증가

