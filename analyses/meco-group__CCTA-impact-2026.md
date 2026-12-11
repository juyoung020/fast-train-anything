# meco-group/CCTA-impact-2026

## 개요
CCTA 2026 "Numerical Optimization and MPC" 워크숍 교재. CasADi 기초 → Arduino Alvik 이동로봇 MPC(`alvik_mpc_tutorial`) → Furuta 진자 스윙업(`impact_tutorial`, Impact/rockit, FATROP 대 acados). 성능 수치는 없지만 실시간 수신 지평선 MPC 래퍼의 실전 규칙이 잘 정리돼 있다.

## 속도 주장
없음. `--benchmark` 가 장비별로 풀이 시간 분포를 찍게 돼 있을 뿐.

## 기법
### 1. 한 번 컴파일 + 시프트 웜스타트 (`compile-ocp-once-to-function`, `shifted-warm-start-mpc`)
- 위치: `alvik_mpc_tutorial/mpc.py` `MPCSolver`.
- `to_function` 으로 OCP 를 함수화(입력: 현재 상태·목표·장애물·초기 추정), 성공 시 해를 한 칸 밀어 다음 초기값.
```python
self._guess = (np.r_[vs[1:N], vs[N - 1]].reshape(1, N), ...)
# 실패 시: self._reset_guess(...)  — 실패 반복값으로 웜스타트 금지
```
- 함정: `grid="control"` 은 마지막 열을 반복 → 제어는 `grid="control-"`.
- 학습: MPC 상대/교사를 롤아웃에 넣을 때 그대로 쓰는 패턴.

### 2. 동역학적으로 일관된 냉시작 (`dynamically-consistent-cold-guess`)
- 직선-목표 추정은 장애물 근처에서 "0-iteration failures", 제자리 정지 추정은 13–49회로 수렴(코드 주석의 측정).

### 3. 꼬리 지연 보고 (`tail-latency-budget-report`)
- 200 주기, 평균·중앙·p95·최대 + 예산 대비 p95 비율 + 비정상 상태 수.

### 4. Release 빌드, partial condensing
- `design5.py`: `set_cmake_build_type('Release')`, Ninja+clang. README Step 3 은 Debug→Release 속도 차이를 직접 확인하라고 시킴.
- acados 경로: `PARTIAL_CONDENSING_HPIPM`, `qp_solver_cond_N=5`, N=25.

## 검증·측정
- FATROP 결과와 acados 결과 비교(Step 5), 1000 샘플 폐루프 시뮬(`simulate.py`).

## 반면교사
- 실패 해로 웜스타트 → 연쇄 실패. 직선 냉시작 추정 → 장애물 근처 실패.

## 출처
- https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py
- https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/design5.py
- https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/README.md
