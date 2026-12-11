# 특이값 사전분포 + 잡음으로 정칙화한 복원 (`prior-regularized-reconstruction`)

- 분류: `linear-algebra`
- 병목: `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/pysensors](../../analyses/dynamicslab__pysensors.md)

- 근거: [pysensors/reconstruction/_sspor.py · SSPOR.predict / _regularized_reconstruction (prior_cov = 1/prior**2)](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/reconstruction/_sspor.py)
- 학습에 쓰는 법: 센서 수가 기저 수보다 적을 때도 안정적인 상태 추정(부분 관측 RL 의 상태 복원기).
- 함정: noise 기본값이 prior 평균 — 실제 센서 잡음과 다르면 과·저정칙화

