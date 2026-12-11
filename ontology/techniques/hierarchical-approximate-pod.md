# HAPOD - 트리 구조로 스냅샷을 나눠 POD 를 병렬·점진 압축 (`hierarchical-approximate-pod`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/algorithms/hapod.py · Node / hapod](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/hapod.py)
- 학습에 쓰는 법: 메모리에 다 안 들어가는 롤아웃 스냅샷에서 분산·스트리밍 POD 로 기저를 만든다.
- 함정: 각 노드 허용오차를 트리 깊이에 맞춰 배분해야 전체 오차 보장

