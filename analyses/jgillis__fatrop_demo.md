# jgillis/fatrop_demo

## 개요
CasADi 3.6.7 에 기본 포함된 FATROP(일반화 Riccati + BLASFEO 내부점 OCP 솔버)의 사용 데모. 자전거 모델 시간최적 경로(장애물 회피, N=20, RK4 4소구간)를 `ipopt_nlpsol.py`(Ipopt)와 `fatrop_nlpsol.py`/`fatrop_opti.py`(FATROP)로 나란히 푼다. 속도 수치는 없고, "구조 솔버가 구조를 보게 하려면 문제를 어떻게 써야 하나"가 교훈이다.

## 속도 주장
| 항목 | 값 |
|---|---|
| 없음 | README·코드에 수치 없음 (영상 설명) |

## 기법
### 1. 단계 순서 변수 배치 (`stagewise-variable-ordering-for-structure-detection`)
- 병목: 일반 희소 NLP 로 보면 KKT 분해가 지평선에 대해 구조를 못 씀.
- 위치: `fatrop_nlpsol.py` 루프 — `X_k, T_k, U_k` 순서로 `x` 에 추가, `structure_detection="auto"`.
- Ipopt 판은 `[T] + X + U` 로 묶어 둔다. 같은 문제라도 FATROP 은 단계 순서가 필요.
- 학습에 쓰는 법: MPC 교사로 시연 데이터를 대량 생성할 때 구조 솔버 + 단계 순서 정식화.

### 2. 전역 변수 복제 (`replicate-global-parameter-per-stage`)
- 최종 시간 T 를 단계마다 변수로 두고 `T[k+1]-T[k]=0`. 동역학 함수엔 `T[k]/N` 을 dt 로 넘긴다.
```python
g.append(X[k+1]-F(X[k],U[k],T[k]/N))
g.append(T[k+1]-T[k])
```
- 함정: 전역 변수 하나가 전 단계와 결합하면 띠 구조가 깨짐.

### 3. 등식 표시 (`explicit-equality-flags`), 장벽 초기값 (`solver-warm-start`), JIT (`casadi-jit-helper-functions`)
- `options["equality"]`, `{"mu_init": 0.1}`, 주석 처리된 `jit` + `ccache gcc -O3`.

## 검증·측정
- `debug_fatrop.py`: `debug=True` 로 나온 `debug_fatrop_{A,B,C,D,I,actual,errors}.mtx` 를 `plt.spy` 로 겹쳐 그려 감지 실패 행 표시.

## 반면교사
- Ipopt 식 전역 T 정식화를 그대로 FATROP 에 넣으면 구조 감지 실패.

## 출처
- https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py
- https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/ipopt_nlpsol.py
- https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/debug_fatrop.py
