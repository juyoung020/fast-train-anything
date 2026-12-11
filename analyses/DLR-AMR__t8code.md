# DLR-AMR/t8code 분석

## 개요
트리 숲(forest of trees) 위 적응 격자(AMR) 관리 C/C++ 라이브러리. 선·사각/육면체(p4est Morton)·삼각/사면체(TM curve)·프리즘·피라미드 혼합. MPI 분산, 정밀화·조대화·2:1 균형·가중 분할·고스트·검색. commit 4d2175a.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 100만 MPI rank, 1조 요소까지 확장 | README.md | 저장소 내 측정 결과 없음 |
| 균일 미세 격자 대비 수 자릿수 가속 | README.md | 정성 |

## 기법
1. **적응 격자** — `t8_forest_adapt.cxx`: 사용자 콜백으로 정밀화/조대화, `t8_forest_adapt_coarsen_recursive` 로 가족 단위 재귀 조대화. 계산은 관심 영역에만.
2. **공간채움곡선 선형 id** — `t8_standalone_implementation.hxx` `element_get_linear_id`: 조상으로 올라가며 앞 형제들의 잎 수를 더해 SFC 위치 계산. 요소 배열은 SFC 순으로 저장되고 분할은 연속 구간 = 통신 최소·캐시 지역성.
3. **가중 누적합 분할** — `t8_forest_partition.cxx` `t8_forest_partition_compute_new_offset`: 지역 가중합 → `MPI_Exscan` 으로 앞 rank 합 → 전체합 Bcast → 요소를 훑으며 `forest_weight*iproc/mpisize` 경계를 넘을 때마다 오프셋 기록(빈 분할 대비 while). 가중치 없으면 `floor(N*i/P)`.
4. **공유메모리 오프셋 배열** — `t8_shmem_array_*`: 노드 내 rank 가 분할표를 공유.
5. **템플릿 요소 스킴 + 메모리 풀** — `t8_standalone_scheme<TEclass>`, `if constexpr`, `sc_mempool`.
6. **내장 프로파일** — `forest->profile->*_runtime` 과 `benchmarks/t8_time_*.cxx` 의 `sc_stats`.

## 학습에 쓰는 법
- 비용이 다른 환경을 여러 GPU 에 나눌 때 3번 방식(비용 누적합 경계).
- 에이전트·입자 Morton 정렬로 이웃 탐색 지역성.

## 검증·측정
gtest 테스트스위트 + codecov, 디버그 빌드 불변식(`t8_forest_partition_test_desc` 가 rank 경계의 SFC 순서 확인). 벤치는 반복 + rank 통계.

## 반면교사
- 교체 가능한 SFC 를 위해 일반화한 linear id 계산은 반복 루프(비트 연산 전용보다 느림, 추정).

## 출처
- https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_partition.cxx
- https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_forest/t8_forest_adapt.cxx
- https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx
- https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/benchmarks/t8_time_fractal.cxx
