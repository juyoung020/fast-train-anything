# rank 별 균등 분할 인덱스(load_balance_inds) (`static-rank-partition`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mpi.py · load_balance_inds](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mpi.py)
- 학습에 쓰는 법: 시뮬 샘플을 MPI rank 에 고르게 나눠 데이터 생성·통계 계산.
- 함정: 파이썬 for 루프로 n 번 돌며 라운드로빈 배정(n 큰 경우 느림, 추정: np.array_split 로 대체 가능).

