# all-gather/reduce-scatter/all-reduce 결합 임계 바이트 조정 (`collective-combine-threshold`)

- 분류: `communication-overlap`
- 병목: `communication`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [docs/gpu_performance_tips.md · --xla_gpu_all_reduce_combine_threshold_bytes 등](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md)
- 학습에 쓰는 법: 작은 기울기 텐서 여러 개의 집합 통신을 묶어 호출 수를 줄인다.

