# 스텝 진단 출력 계산 시 반환된 미분값을 RK4 첫 스테이지(k1)로 재사용해 RHS 중복 평가 제거 (`reuse-diagnostic-as-rk-stage`)

- 분류: `kernel-structure`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [shahilrozmi/c172s-flight-dynamics-autopilot-lab](../../analyses/shahilrozmi__c172s-flight-dynamics-autopilot-lab.md)

- 근거: [simulateC172sNonlinearAutopilot.m · simulateC172sNonlinearAutopilot](https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/simulateC172sNonlinearAutopilot.m)
- 학습에 쓰는 법: RL 환경에서 관측·보상·진단에 쓰이는 공력·가속도 평가와 적분기 첫 스테이지(k1)를 한 번의 RHS 호출로 합쳐 스텝당 물리 호출 수를 20% 줄인다(추정).
- 함정: 진단 계산과 k1 평가 시점 사이에 제어기 상태나 환경 입력이 바뀌면 k1이 무효화됨

```
% Retain the derivative returned with the diagnostic calculation. This
% is the RK4 k1 evaluation at the same state, supervisor and environment,
% so recomputing it below only repeats the complete nonlinear plant RHS.
[k1,diagnostic] = closedLoopDerivative(z,supervisor,delay,wind,gust,model);
```

