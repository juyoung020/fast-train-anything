# 전체 최소제곱(TLSQ) 투영으로 잡음 편향 제거 (`tlsq-denoising`)

- 분류: `problem-structure`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- 근거: [pydmd/utils.py · compute_tlsq](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py)
- 학습에 쓰는 법: 잡음 많은 센서 궤적으로 시스템 식별할 때 X·Y 를 공통 부분공간에 투영해 고유값 편향을 줄인다.

