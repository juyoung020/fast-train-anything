# 파라미터·기울기를 연속 버퍼로 두고 버킷 단위로 기울기가 준비되는 즉시 async reduce-scatter/all-reduce 발행(_coalescing_manager) (`bucketed-grad-reduce-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/distributed/param_and_grad_buffer.py · _ParamAndGradBucketGroup.start_grad_sync / finish_grad_sync / register_grad_ready](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/distributed/param_and_grad_buffer.py)
- 학습에 쓰는 법: 데이터 병렬 역전파와 기울기 통신을 겹치는 표준 패턴. 버킷 크기가 지연·대역폭 균형점.
- 함정: 첫 배치·기울기 누적 중엔 no-op 처리 필요(start_grad_sync 주석).

