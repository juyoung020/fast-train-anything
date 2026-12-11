# 정상상태 칼만 이득을 DARE로 한 번 풀어 고정 이득으로 사용 (`steady-state-gain-precompute`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [c4dynamics/c4dynamics](../../analyses/c4dynamics__c4dynamics.md)

- 근거: [c4dynamics/filters/kalman.py · kalman.__init__ (steadystate, solve_discrete_are, _Kinf)](https://github.com/c4dynamics/c4dynamics/blob/fcfc9646cad38d8c9621b0f8094847475f33a730/c4dynamics/filters/kalman.py)
- 학습에 쓰는 법: 관측 필터(칼만)를 RL 환경 안에 넣을 때 시불변이면 공분산 전파·역행렬을 매 스텝 하지 않고 고정 이득 한 번 곱으로 바꾼다
- 함정: 시불변 F·H·Q·R 일 때만 유효, 초기 과도 구간의 최적성은 포기

```
if steadystate:
    self.P = solve_discrete_are(self.F.T, self.H.T, self.Q, self.R)
    self._Kinf = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
```

