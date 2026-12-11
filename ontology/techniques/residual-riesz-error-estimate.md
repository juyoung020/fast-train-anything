# 잔차를 축소 공간에 투영한 오프라인 오차추정(ResidualReductor) (`residual-riesz-error-estimate`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/reductors/residual.py · ResidualReductor.reduce](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/reductors/residual.py)
- 학습에 쓰는 법: 대리모델 신뢰구간을 전체 해 없이 계산해 RL 중 대리모델 사용 여부를 판정한다.
- 함정: riesz_representatives 는 내적 연산자 역행렬 적용이 필요

