# TP의 all-reduce를 reduce-scatter + all-gather로 쪼개 LayerNorm·dropout 구간 활성을 시퀀스 축으로 분할 (`sequence-parallelism`)

- 분류: `parallelism-model`
- 병목: `activation-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/tensor_parallel/layers.py · LinearWithGradAccumulationAndAsyncCommunication (sequence_parallel), gather_from_sequence_parallel_region / reduce_scatter_to_sequence_parallel_region](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py)
- 학습에 쓰는 법: TP를 이미 쓴다면 통신량 증가 없이 활성 메모리를 TP 배수로 줄인다.

