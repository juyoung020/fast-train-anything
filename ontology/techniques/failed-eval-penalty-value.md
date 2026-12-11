# 실패·비물리 결과는 목적값 0 으로 처리 (`failed-eval-penalty-value`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 4개

다른 이름: 불가능한 후보는 예외 대신 무한대 목적값으로 점수화 / 실패 평가에 극단값 장벽 대입 / 실패·발산한 시뮬은 목적값을 큰 값(value_if_failed)으로 두어 진화에서 자연 도태 / 실패·비물리 결과는 목적값 0 으로 처리

## 사례

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [airfoil_wrapper.m · if CLD_max_val > 300 || CLD_max_val < 0 ... error_flag = 55](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoil_wrapper.m)
- 학습에 쓰는 법: 시뮬 발산 샘플을 상수 벌점으로 막아 최적화가 멈추지 않게
- 함정: 실패와 진짜 나쁜 설계가 같은 값 — 원인은 err.flg 파일에만 남음

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- 근거: [sb_arch_opt/algo/pymoo_interface/storage_restart.py · ArchOptEvaluator._apply_extreme_barrier](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/pymoo_interface/storage_restart.py)
- 학습에 쓰는 법: NaN 으로 끝난 학습 결과를 진화 알고리즘이 확실히 버리게 한다.

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- 근거: [glennopt/base/individual.py · Individual.IsFailed](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/individual.py), [README.md · Why this tool?](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/README.md)
- 학습에 쓰는 법: RL 하이퍼파라미터 탐색에서 발산·NaN 실행을 예외로 멈추지 말고 벌칙 점수로 기록해 탐색을 계속.
- 함정: 벌칙값이 너무 크면 정규화(대리모델 스케일러)가 망가질 수 있음(추정)

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- 근거: [src/pysurrogate/dace/fit.py · DaceFitError](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- 학습에 쓰는 법: HPO 에서 발산·NaN 학습 시도는 큰 손실로 기록해 탐색이 계속되게 한다.
- 함정: 숨은 nugget 자동 증가(auto-repair)는 일부러 하지 않음 — 정칙화는 noise 로 명시

```
Raised instead of a bare ``Exception`` so theta optimizers can ``except`` it and
treat the offending theta as an infinite objective -- rejecting the step instead
of letting the failure abort the whole search. An infeasible theta should *score
badly*, not crash.
```

