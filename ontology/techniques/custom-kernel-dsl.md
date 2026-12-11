# Pallas 로 블록 단위 사용자 커널(+비용 추정) (`custom-kernel-dsl`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/pallas/pallas_call.py · pallas_call](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pallas/pallas_call.py), [jax/_src/pallas/cost_estimate.py · cost estimate](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pallas/cost_estimate.py)
- 학습에 쓰는 법: XLA 가 융합 못하는 핫스팟(커스텀 어텐션·시뮬 커널)을 Pallas 로 직접 작성해 jit 그래프에 넣는다.

