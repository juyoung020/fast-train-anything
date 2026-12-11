# 스칼라 템플릿 기반 분기 없는(branch-free) 대기·중력·좌표 변환 모델로 AD·EKF 테이프 재녹화 최소화 (`branch-free-ad-environment`)

- 분류: `differentiation`
- 병목: `branch-divergence`, `recompilation`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- 근거: [README.md · Environment Models](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/README.md), [Aetherion/FlightDynamics/Policies/PolicyConcepts.h · PolicyConcepts](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/FlightDynamics/Policies/PolicyConcepts.h)
- 학습에 쓰는 법: 자동미분·GPU 커널·EKF 선형화 대상 환경 모델에서 구간 분기를 제거해 테이프 무효화와 워프 분기를 줄인다.
- 함정: 비스무드 구간 근사 오차가 물리 허용오차 내에 있는지 검증 케이스로 확인해야 함

```
// Branch-free formulations designed for AD and Kalman filtering
```

