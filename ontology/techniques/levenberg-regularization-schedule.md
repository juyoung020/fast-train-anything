# 정규화 μ를 스텝 길이에 따라 ×10 증가 / ÷5 감소 (`levenberg-regularization-schedule`)

- 분류: `convergence-control`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- 근거: [include/crocoddyl/core/solvers/fddp.hxx · reg_incfactor_(10), reg_decfactor_(5), increaseRegularization / decreaseRegularization](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- 학습에 쓰는 법: 2차 방법 기반 정책 최적화·시스템 식별의 감쇠 계수 스케줄 참고.
- 함정: Vxx 와 Qxx·Quu 대각에 같은 preg_ 를 더한다.

