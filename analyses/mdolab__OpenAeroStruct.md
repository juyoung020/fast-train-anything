# mdolab/OpenAeroStruct

- 커밋 `011f43c8`, Python(OpenMDAO), Apache-2.0, 별 291. VLM + 보 FEM 공탄성 기울기 기반 설계 최적화.
- relevance: partial — 미분 가능 시뮬의 adjoint·희소 야코비안 설계 교본.

## 속도 주장
없음.

## 기법
### 1. 분해 재사용 + adjoint (`factor-apply-split`, `implicit-adjoint-component`)
```python
def solve_nonlinear(self, inputs, outputs):
    self.lu = lu_factor(inputs["mtx"])
    outputs["circulations"] = lu_solve(self.lu, inputs["rhs"])
def solve_linear(self, d_outputs, d_residuals, mode):
    if mode == "fwd": ... lu_solve(self.lu, ..., trans=0)
    else:             ... lu_solve(self.lu, ..., trans=1)
```
- 구조는 `fem.py`에서 `splu(K)`(희소 CSC). 잔차 R = AΓ − rhs의 해석 편미분.

### 2. 희소 편미분 사전 선언 (`declared-sparse-partials`)
- `eval_mtx.py`: rows/cols 계산 후 중복 인덱스 제거, 대칭 날개 y 뒤집기. `fem.py`: ny×12×12 블록 강성, `vec_size` 다중 우변 배치.

### 3. 스칼라만 복소스텝 (`scalar-input-complex-step`)
- `declare_partials(..., "alpha", method="cs")` — 주석: "alpha is just a scalar".

### 4. einsum Biot-Savart (`einsum-vectorized-biot-savart`)

## 검증
- 모든 컴포넌트 `check_partials(method="cs", step=1e-40)` + `assert_check_partials(rtol=1e-6)`.

## 반면교사
- `linearize`에서 `lu_factor` 재호출 — 같은 행렬 분해 중복.

## 학습에 쓰는 법
- 미분 가능 시뮬(공탄성·VLM) 기반 설계·제어 학습에서 풀이를 펼쳐 역전파하지 말고 암시적 adjoint.

## 출처
- https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/solve_matrix.py
- https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/structures/fem.py
- https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py
- https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/tests/aerodynamics_tests/test_eval_mtx.py
