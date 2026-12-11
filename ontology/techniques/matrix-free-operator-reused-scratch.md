# 희소행렬 대신 Cython matvec 을 LinearOperator 로 감싸 메모리 절약, 면 스크래치는 재사용하되 출력은 매번 새로 할당 (`matrix-free-operator-reused-scratch`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [nasa/puma](../../analyses/nasa__puma.md)

- 근거: [python/pumapy/physics_models/finite_volume/isotropic_conductivity.py · IsotropicConductivity.setup_cond_matrices](https://github.com/nasa/puma/blob/396ce1ad58db8dce65f693d42c576c43450fa7a0/python/pumapy/physics_models/finite_volume/isotropic_conductivity.py)
- 학습에 쓰는 법: 큰 격자 선형계(압력·확산)는 행렬을 만들지 말고 stencil matvec 으로 풀되, 반복법이 이전 곱 결과를 보관하는지 확인하고 버퍼 재사용 범위를 정한다.
- 함정: 출력 버퍼까지 재사용하면 BiCGSTAB 가 이전 곱을 다시 읽어 결과가 틀림

```
hy, hz = np.empty(self.len_x), np.empty(self.len_xy)  # face scratch, reused by every product
# a fresh output per product: bicgstab still reads an iteration's first product after the second
def matvec(x):
    y = np.empty(n)
    matvec_cy(np.ascontiguousarray(x, dtype=float).ravel(), y, cond, fixed, hy, hz, side_bc, plates)
    return y
```

