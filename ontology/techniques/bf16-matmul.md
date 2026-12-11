# A100 이후 GPU 에서 Dense 층 bfloat16 (`bf16-matmul`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [docs/gpu_performance_tips.md · Matmul precision](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md)
- 학습에 쓰는 법: 정책·가치망 matmul 을 bf16 으로, 시뮬 상태는 fp32 로 유지.

