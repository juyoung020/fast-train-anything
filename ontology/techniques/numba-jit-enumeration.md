# 조합 열거·검증 루프를 numba njit(parallel)로 컴파일하고 사전 워밍업 (`numba-jit-enumeration`)

- 분류: `jit-compilation`
- 병목: `python-overhead`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- 근거: [adsg_core/optimization/assign_enc/matrix.py · _branch_matrices](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/matrix.py), [adsg_core/optimization/assign_enc/selector.py · EncoderSelector.initialize_numba](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/selector.py)
- 학습에 쓰는 법: 시간 상한으로 판정하는 자동 선택·벤치마크 앞에는 반드시 JIT 워밍업을 둔다.
- 함정: JIT 컴파일 시간이 시간 상한(0.25 s)을 잡아먹지 않게 작은 문제로 먼저 한 번 돌려 컴파일한다

```
@numba.njit(parallel=True)
def _branch_matrices(i_src, current_matrix, ...):
def initialize_numba(self):
    """Run a simple encoding problem so that numba functions are JIT compiled
    and compilation time doesn't influence selection timeouts"""
```

