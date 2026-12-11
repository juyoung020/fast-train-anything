# 계층 설계벡터를 유효값으로 보정하고 비활성 변수 대체해 중복 평가 제거 (`hierarchical-x-correction-imputation`)

- 분류: `problem-structure`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- 근거: [sb_arch_opt/design_space.py · ArchDesignSpace.correct_x / impute_x / imputation_ratio](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/design_space.py), [sb_arch_opt/correction.py · EagerCorrectorBase / ClosestEagerCorrector](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/correction.py)
- 학습에 쓰는 법: 조건부 하이퍼파라미터(예 옵티마이저=Adam 일 때만 beta)는 비활성 값을 고정 대체해 같은 설정을 두 번 돌리지 않는다.
- 함정: eager 보정은 유효 설계벡터 전체 열거가 필요 — 조합 폭발 시 lazy 보정 사용

