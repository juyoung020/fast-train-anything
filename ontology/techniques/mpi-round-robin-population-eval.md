# 개체 i 를 rank = i % size 에 배정해 평가, gather/bcast 로 세대 동기화 (`mpi-round-robin-population-eval`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sandialabs/oso-airfoils](../../analyses/sandialabs__oso-airfoils.md)

- 근거: [runfiles/ga_new_generation_mpi_nsga2_v2.py · newGeneration](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/ga_new_generation_mpi_nsga2_v2.py)
- 학습에 쓰는 법: 진화형 정책 탐색에서 개체 평가를 MPI rank 에 나눠 뿌린다(평가 시간 편차가 크면 동적 큐가 낫다).
- 함정: 정적 라운드로빈 배정은 평가 시간이 들쭉날쭉(xfoil 수렴 실패 등)하면 가장 느린 rank 를 기다림

```
if i % size == rank: ...
result = comm.gather(result, root=0)
resultantPop = comm.bcast(resultantPop, root=0)
```

