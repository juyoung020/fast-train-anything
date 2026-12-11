# 근사(저차) 야코비안 dRdWTPC 로 ASM+ILU(k) 전처리, GMRES (`approximate-jacobian-preconditioner`)

- 분류: `linear-algebra`
- 병목: `ill-conditioning`, `iteration-count`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- 근거: [src/adjoint/DALinearEqn/DALinearEqn.C · createMLRKSP (gmresRestart, asmOverlap, pcFillLevel, jacMatReOrdering)](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DALinearEqn/DALinearEqn.C), [src/adjoint/DASolver/DASolver.C · calcdRdWT(isPC=1)](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DASolver/DASolver.C)
- 학습에 쓰는 법: 정확한 연산자는 matrix-free 로, 전처리기는 싼 근사 행렬로 만들어 분리한다.
- 함정: fill level 2 초과는 메모리 지수 증가
- 함정: 행렬 재정렬(nd, rcm)로 메모리 절감

```
pcFillLevel: how many leve fill-in to use for PC. This is a critical
parameters for convergence rate. Usually set it to 1. Setting it to a higher
number increase the convergence, however, the memory usage generally grows exponetially.
```

