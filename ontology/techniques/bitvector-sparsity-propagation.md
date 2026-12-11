# 64비트 정수 하나에 방향 64개를 실어 의존성(희소성) 전파, 큰 문제는 거친 블록부터 세분 (`bitvector-sparsity-propagation`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [casadi/casadi](../../analyses/casadi__casadi.md)

- 근거: [casadi/core/function_internal.cpp · FunctionInternal::get_jac_sparsity_gen (bvec_size, nsweep), get_jac_sparsity_hierarchical](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/function_internal.cpp)
- 학습에 쓰는 법: 야코비안 희소 패턴을 한 번 싸게 구해 이후 미분·선형계 구조를 고정한다.

