# 역방향 AD 테이프로 [dR/dW]^T·v 를 행렬 없이 계산(MatShell) (`jacobian-free-adjoint-vjp`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- 근거: [src/adjoint/DASolver/DASolver.C · initializedRdWTMatrixFree, dRdWTMatVecMultFunction](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C)
- 학습에 쓰는 법: 미분 가능 PDE 환경에서 수반 선형계를 풀 때 야코비안 전치를 저장하지 말고 VJP 를 Krylov 연산자로 넘긴다.
- 함정: 행렬-벡터 곱마다 테이프를 다시 초기화해야 함(globalADTape4dRdWTInitialized = 0)

```
MatCreateShell(PETSC_COMM_WORLD, localSize, localSize, PETSC_DETERMINE, PETSC_DETERMINE, this, &dRdWTMF_);
MatShellSetOperation(dRdWTMF_, MATOP_MULT, (void (*)(void))dRdWTMatVecMultFunction);
// We use the reverse-mode AD to compute vecY in a matrix-free manner
```

