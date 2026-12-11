# 잔차 스케일링·조건수(rcond) 검사·경계 클램핑 백트래킹 선탐색을 결합한 트림 뉴턴 풀이기 (`scaled-bounded-newton-linesearch`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [shahilrozmi/c172s-flight-dynamics-autopilot-lab](../../analyses/shahilrozmi__c172s-flight-dynamics-autopilot-lab.md)

- 근거: [solveC172sNonlinearTrim.m · solveC172sNonlinearTrim](https://github.com/shahilrozmi/c172s-flight-dynamics-autopilot-lab/blob/e4a6152847aec23a392f9c68ade67b36b33a40ce/solveC172sNonlinearTrim.m)
- 학습에 쓰는 법: 초기 에피소드 트림이나 평형점 계산에서 힘/모멘트 단위 차이로 인한 조건수 악화를 잔차 스케일링으로 완화해 수렴 반복 횟수를 줄인다.
- 함정: 경계에 닿아 클램핑된 방향에서는 중앙차분 폭이 0이 될 수 있어 별도 퇴화 검사가 필요함

```
scaled = residual./model.solver.residualScale;
if rcond(jacobian) < 1e-12, error(...); end
step = -jacobian\scaled;
candidate = min(model.solver.upper,max(model.solver.lower,z+factor*step));
```

