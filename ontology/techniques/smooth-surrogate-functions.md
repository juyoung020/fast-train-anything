# max/min/abs 를 hardness 조절 softmax 류로 매끈하게 (`smooth-surrogate-functions`)

- 분류: `problem-structure`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- 근거: [aerosandbox/numpy/surrogate_model_tools.py · softmax(hardness|softness) / softmin](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/surrogate_model_tools.py), [aerosandbox/aerodynamics/aero_3D/aero_buildup_submodels/softmax_scalefree.py · softmax_scalefree](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/aerodynamics/aero_3D/aero_buildup_submodels/softmax_scalefree.py)
- 학습에 쓰는 법: 미분 가능 시뮬·보상에서 max/clip 을 매끈한 근사로 바꾸면 기울기 기반 최적화·정책 기울기가 안정.
- 함정: hardness 가 너무 크면 다시 미분 불연속에 가까워지고, 작으면 모델 편향

