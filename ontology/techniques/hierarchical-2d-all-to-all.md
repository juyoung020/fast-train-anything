# 2DH all-to-all — 노드 안(NVLink)에서 먼저 모으고 노드 간은 큰 메시지로 한 번 (`hierarchical-2d-all-to-all`)

- 분류: `communication-overlap`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [microsoft/Tutel](../../analyses/microsoft__Tutel.md)

- 근거: [tutel/impls/communicate.py · use_2dh / local_size](https://github.com/microsoft/Tutel/blob/f6610fd55b6b694ad9f033306b87cf37468f87c3/tutel/impls/communicate.py)
- 학습에 쓰는 법: 수백 GPU 이상 EP 에서 작은 메시지 다수를 줄임.
- 함정: nproc_per_node 가 노드의 실제 GPU 수와 같아야 함, 규모 클 때만 이득

