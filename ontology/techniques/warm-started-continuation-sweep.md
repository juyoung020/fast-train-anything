# T2 양력계수 스윕에서 직전 수렴 받음각을 초기 추정으로 재사용하고 최초 실패 시 냉시동 재시도 없이 경계 구간만 세분화 (`warm-started-continuation-sweep`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [jxjo/AirfoilEditor](../../analyses/jxjo__AirfoilEditor.md)

- 근거: [airfoileditor/model/nf_driver.py · Neuralfoil_Evaluator._predict_T2](https://github.com/jxjo/AirfoilEditor/blob/6d3686e499452650c194cd26fd0f8ab1e43eb36b/airfoileditor/model/nf_driver.py)
- 학습에 쓰는 법: 파라메트릭 스윕이나 순차 트림에서 인접 해를 초기값으로 잇고, 수렴 불가 영역을 감지하면 즉시 중단해 낭비 평가를 막는다.
- 함정: 비단조 곡선(실속 이후)에서는 최초 실패 중단 정책이 물리적 cl_max를 약간 과소평가할 수 있음

```
for cl_target in cl_targets:
    solution = cls._solve_T2_point(kulfan_parameters, meta, model_size, float(cl_target), alpha_guess=alpha_guess)
    if solution is None:
        failed_cl = float(cl_target)
        break
```

