# 노드 내 공유메모리 오프셋 배열 (`shared-memory-offset-array`)

- 분류: `multi-device`
- 병목: `communication`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- 근거: [src/t8_forest/t8_forest_partition.cxx · t8_forest_partition_create_offsets (t8_shmem_array_allgather)](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_partition.cxx)
- 학습에 쓰는 법: 같은 노드의 여러 학습 프로세스가 공통 표(분할표·리플레이 메타)를 복제 없이 공유

