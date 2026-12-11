# 요소 가중치 누적합(Exscan)으로 균등 부하 분할 (`weighted-prefix-partition`)

- 분류: `multi-device`
- 병목: `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- 근거: [src/t8_forest/t8_forest_partition.cxx · t8_forest_partition_compute_new_offset](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_partition.cxx)
- 학습에 쓰는 법: 비용이 다른 환경(에피소드 길이·충돌 수)을 여러 GPU/프로세스에 나눌 때 비용 가중 누적합으로 경계 결정
- 함정: 빈 분할이 생길 수 있어 if 가 아닌 while 로 처리

```
sc_MPI_Exscan (&local_partition_weight, &local_offset, 1, sc_MPI_DOUBLE, sc_MPI_SUM, comm);
...
accumulated_weight += weight_fcn (forest_from, ltreeid, ielm);
while (accumulated_weight > forest_weight * iproc / mpisize) { ... }
```

