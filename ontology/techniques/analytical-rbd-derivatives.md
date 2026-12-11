# 동역학 알고리즘의 해석적 미분(RNEA/ABA/접촉 동역학 미분, 2차 미분) (`analytical-rbd-derivatives`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/algorithm/aba-derivatives.hpp · computeABADerivatives](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/algorithm/aba-derivatives.hpp), [include/pinocchio/algorithm/rnea-second-order-derivatives.hpp · ComputeRNEASecondOrderDerivatives](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/algorithm/rnea-second-order-derivatives.hpp), [include/pinocchio/src/algorithm/aba.hxx · data.oh[i] = data.oYcrb[i] * ov; // necessary for ABA derivatives](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/aba.hxx)
- 학습에 쓰는 법: 궤적 최적화·미분 가능 시뮬·모델 기반 RL에서 유한차분/일반 AD 대신 해석적 야코비안을 쓰면 기울기 비용이 순방향 몇 배 수준으로 준다
- 함정: 순방향 단계에서 미분용 중간값(oh, of 등)을 저장해야 해서 Data가 커진다

