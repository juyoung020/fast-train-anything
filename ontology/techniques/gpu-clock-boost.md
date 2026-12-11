# nvidia-smi boost-slider --vboost 1로 메모리 클럭을 낮추고 코어 클럭을 올림(계산 바운드 LLM용) (`gpu-clock-boost`)

- 분류: `diagnose`
- 병목: `compute-bound`
- 사용 저장소: 1개

## 사례

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- 근거: [docs/performance-guide.md · GPU Core Clock Optimization](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- 학습에 쓰는 법: 계산 바운드 확인 후에만.
- 함정: 메모리 대역폭 바운드 작업엔 역효과(추정).

