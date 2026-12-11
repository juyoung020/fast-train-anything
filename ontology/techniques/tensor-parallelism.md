# Linear 가중치를 열/행으로 나눠(Column/RowParallelLinear) GPU 간 all-reduce 한 번으로 MLP·어텐션 블록 분할 (`tensor-parallelism`)

- 분류: `parallelism-model`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/tensor_parallel/layers.py · ColumnParallelLinear / RowParallelLinear](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py)
- 학습에 쓰는 법: 단일 GPU에 안 들어가는 층 폭일 때. 작은 모델엔 데이터 병렬이 우선.
- 함정: 노드 내 NVLink 범위(보통 8) 안에서만 — 노드 간이면 통신이 지배.

