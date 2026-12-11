# ODE·근 찾기·보간을 계산 그래프 노드로 내장 (`embed-solver-in-graph`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/simulate/_odeint.py · integrator](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/simulate/_odeint.py), [src/archimedes/_core/_interpolant.py · interpolant](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_interpolant.py)
- 학습에 쓰는 법: 시뮬 전체(적분+조회표)를 하나의 컴파일 함수로 만들어 파라미터 기울기를 SUNDIALS 민감도/AD 로 얻는다
- 함정: 보간표는 입력에 대해서만 미분 가능(데이터 값에 대해서는 아님)

```
def integrator(func, method: str = "cvodes", atol: float = 1e-6, rtol: float = 1e-3, ...
# interpolant(..., method="linear" | "bspline"), AD only w.r.t. inputs
```

