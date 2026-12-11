# c4dynamics/c4dynamics

commit `fcfc9646cad38d8c9621b0f8094847475f33a730` · MIT · Python · relevance: partial

## 개요
상태공간 모델링·GNC 알고리즘 개발용 파이썬 프레임워크. `state` 클래스(datapoint, rigidbody, quatbody), RK4 적분(`eqm/integrate.py` int3/int6), 칼만·EKF, 시커·레이더 센서, 쿼드콥터 PID. 개체 하나씩 파이썬으로 도는 교육용 구조다.

## 속도 주장
없음.

## 기법
### 정상상태 칼만 이득 사전계산 (steady-state-gain-precompute, 새 기법)
`c4dynamics/filters/kalman.py`:
```python
if steadystate:
    self.P = solve_discrete_are(self.F.T, self.H.T, self.Q, self.R)
    self._Kinf = self.P @ self.H.T @ np.linalg.inv(self.H @ self.P @ self.H.T + self.R)
```
시불변 시스템이면 매 스텝 공분산 전파·S 역행렬을 고정 이득 곱 하나로 대체. RL 환경 관측 필터에 그대로 쓸 수 있다.

## 검증
docstring doctest(`# doctest: +IGNORE_OUTPUT`).

## 반면교사
- `state.store()` 가 매 스텝 `self._data.append([t] + self.X.tolist())`, `__setattr__` 가 변수마다 `_X[idx]` 에 씀 → 배치 불가, 파이썬 오버헤드 지배.
- 적분이 개체 단위 함수 호출. 다수 개체·RL 롤아웃에는 SoA 배열 + 벡터화 적분으로 바꿔야 한다.

## 출처
- https://github.com/c4dynamics/c4dynamics/blob/fcfc9646cad38d8c9621b0f8094847475f33a730/c4dynamics/filters/kalman.py
- https://github.com/c4dynamics/c4dynamics/blob/fcfc9646cad38d8c9621b0f8094847475f33a730/c4dynamics/states/state.py
- https://github.com/c4dynamics/c4dynamics/blob/fcfc9646cad38d8c9621b0f8094847475f33a730/c4dynamics/eqm/integrate.py
