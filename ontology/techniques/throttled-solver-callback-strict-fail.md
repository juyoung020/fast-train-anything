# 반복 콜백은 반복 수만 세고 표시는 제한, 끝나면 비유한·미수렴·breakdown 을 예외로 올림 (`throttled-solver-callback-strict-fail`)

- 분류: `postprocessing-reduction`
- 병목: `correctness-risk`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [nasa/puma](../../analyses/nasa__puma.md)

- 근거: [python/pumapy/physics_models/utils/linear_solvers.py · PropertySolver.solve / SolverDisplay](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/utils/linear_solvers.py)
- 학습에 쓰는 법: 내부 루프 로그는 세기만 하고 출력은 드물게, 실패는 조용히 넘기지 말고 예외로.

