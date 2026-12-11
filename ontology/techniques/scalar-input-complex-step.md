# 스칼라 입력만 복소스텝 편미분, 나머지는 해석적 (`scalar-input-complex-step`)

- 분류: `differentiation`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- 근거: [openaerostruct/aerodynamics/eval_mtx.py · declare_partials(vel_mtx_name, "alpha", method="cs")](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py)
- 학습에 쓰는 법: 입력 차원이 1인 항은 해석적 미분을 손으로 쓰지 말고 복소스텝 1회로 정확한 미분.

