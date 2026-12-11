# einsum·브로드캐스트로 Biot-Savart 영향 행렬 일괄 계산 (`einsum-vectorized-biot-savart`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- 근거: [openaerostruct/aerodynamics/eval_mtx.py · _compute_finite_vortex / _compute_semi_infinite_vortex / EvalVelMtx.compute](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py)
- 학습에 쓰는 법: 파이썬 이중 루프 대신 (평가점×패널×3) 텐서 연산으로 numpy 오버헤드 제거 — GPU(JAX) 이식도 쉬움.

