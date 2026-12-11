# 미분 행렬 D 와 상태 크기 단위행렬의 크로네커 곱으로 결함(defect) 희소 Jacobian 상수 선언 (`sparse-partials-kron`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- 근거: [dymos/transcriptions/pseudospectral/components/radau_defect_comp.py · sp.kron(sp.csr_matrix(self._D), sp.eye(size), format='coo')](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/transcriptions/pseudospectral/components/radau_defect_comp.py)
- 학습에 쓰는 법: 선형·상수 블록의 미분은 구조로 한 번 선언하고 매 반복 재계산하지 않는다.
- 함정: 상수 편미분은 val= 로 setup 에서 한 번만 — compute_partials 에서 다시 쓰지 않는다.

```
sparse_D_of_size = sp.kron(sp.csr_matrix(self._D), sp.eye(size), format='coo')
r, c = sparse_D_of_size.nonzero()
self.declare_partials(of=var_names['rate_defect'], wrt=..., rows=r, cols=c, val=sparse_D_of_size.data)
```

