# ILU 분해는 의존 그래프 색칠 + 여러 번 스윕(반복 수렴), 삼각 풀이는 레벨 스케줄(1회 정확)로 GPU 병렬화 (`colored-iterative-ilu-level-trsv`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/src/linear_algebra/CSysMatrixGPU.cu · IluFactorColorKernel / IluForwardKernel / IluBackwardKernel](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/src/linear_algebra/CSysMatrixGPU.cu)
- 학습에 쓰는 법: 순차 의존이 있는 GPU 계산(가우스-자이델, 접촉 반복)을 색칠 독립집합 스윕으로 바꾸면 launch 수가 레벨 수보다 훨씬 적어진다
- 함정: 색칠 스윕은 근사라 스윕 수(ilu_gpu_sweeps)를 정해야 정확한 고정점에 수렴

```
colors are true independent sets of the ILU dependency graph ..., so a color's rows can be
processed with zero races in one kernel launch, but ... several sweeps are needed to converge.
The triangular solves are scheduled by level instead ... one pass over the levels, in order, is exact.
```

