# MPI 마스터가 ready 신호를 보낸 워커에 다음 하중 케이스를 보내는 동적 분배(ready/start/done/exit 태그), 결과는 케이스별 HDF5 (`mpi-dynamic-task-farm`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`
- 사용 저장소: 1개

## 사례

### [DLR-AE/LoadsKernel](../../analyses/DLR-AE__LoadsKernel.md)

- 근거: [loadskernel/program_flow.py · ProgramFlow.run_main_multiprocessing](https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/program_flow.py)
- 학습에 쓰는 법: 길이가 제각각인 평가(시나리오·상대별 판)는 정적 분할 대신 ready 기반 작업 분배로 꼬리 대기를 줄인다.

