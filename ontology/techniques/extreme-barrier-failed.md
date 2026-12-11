# 실패 평가에 극단값 장벽 대입 (`extreme-barrier-failed`)

- 분류: `convergence-control`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- 근거: [sb_arch_opt/algo/pymoo_interface/storage_restart.py · ArchOptEvaluator._apply_extreme_barrier](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/pymoo_interface/storage_restart.py)
- 학습에 쓰는 법: NaN 으로 끝난 학습 결과를 진화 알고리즘이 확실히 버리게 한다.

