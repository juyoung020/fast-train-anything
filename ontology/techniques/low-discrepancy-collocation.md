# Hammersley·Sobol·Halton·LHS 저불일치 샘플로 콜로케이션 (`low-discrepancy-collocation`)

- 분류: `data-pipeline`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- 근거: [deepxde/geometry/sampler.py · sample](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/geometry/sampler.py)
- 학습에 쓰는 법: 리셋 초기조건·도메인 무작위화를 의사난수 대신 저불일치 수열로 뽑아 적은 샘플로 공간을 고르게 덮는다.

