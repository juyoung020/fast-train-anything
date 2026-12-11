# 입력이 같으면 Nexus 재평가 생략 (`same-input-eval-cache`)

- 분류: `memory-layout`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: 같은 x면 목적·제약·기울기 재계산 생략 / 같은 점 재평가를 정확 키 캐시로 제거 / 입력이 같으면 Nexus 재평가 생략

## 사례

### [leadsgroup/RCAIDE_LEADS](../../analyses/leadsgroup__RCAIDE_LEADS.md)

- 근거: [RCAIDE/Framework/Optimization/Common/Nexus.py · Nexus.evaluate](https://github.com/leadsgroup/RCAIDE_LEADS/blob/5d80bd5006828c967cc8d3425e29a9b3a3385608/RCAIDE/Framework/Optimization/Common/Nexus.py)
- 학습에 쓰는 법: 목적·부등식·등식 제약을 따로 묻는 최적화기에서 같은 설계점의 임무 해석을 한 번만 돌린다
- 함정: 매 평가마다 입력 표 전체를 deepcopy

```
if np.all(self.optimization_problem.inputs==self.last_inputs) \
   and self.last_fidelity == self.fidelity_level \
   and self.force_evaluate == False:
    pass
else:
    self._really_evaluate()
```

### [turbo-sim/pysolver_view](../../analyses/turbo-sim__pysolver_view.md)

- 근거: [src/pysolver_view/optimization/evaluation.py · OptimizationEvaluation._evaluate_fitness](https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/optimization/evaluation.py)
- 학습에 쓰는 법: 비싼 시뮬레이션을 목적·제약·기울기 콜백이 따로 부르는 최적화(보상 설계·파라미터 추정)에서 같은 x 호출을 한 번으로 줄인다.
- 함정: 허용오차 비교가 아니라 np.array_equal 정확 비교. 아주 작은 FD 스텝·complex-step 탐침이 다른 점으로 취급되도록 일부러 그렇게 함(주석)
- 함정: 목적과 제약을 한 fitness 벡터로 같이 계산해야 효과가 있다

```
if (use_cache and self.cache["x"] is not None
        and np.array_equal(point, self.cache["x"])):
    return self.cache["fitness"].copy()
```

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/pysolver_view/optimization.py · OptimizationSolver.fitness](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/optimization.py), [turboflow/pysolver_view/optimization.py · OptimizationSolver.gradient](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/optimization.py)
- 학습에 쓰는 법: scipy처럼 목적·제약·기울기를 따로 묻는 최적화기에 모델 한 번 평가 결과를 나눠 주면 평가 횟수가 1/3 수준으로 준다(추정)
- 함정: 유한차분 중 호출(called_from_grad)은 캐시를 갱신하지 않게 분리해야 캐시가 깨지지 않음

```
if np.array_equal(x, self.cache["x"]):
    return self.cache["fitness"]
...
if np.array_equal(x, self.cache["x_jac"]):
    return self.cache["gradient"]
```

