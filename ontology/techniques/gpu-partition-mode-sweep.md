# GPU 파티션 모드(SPX/CPX, NPS)별 처리량 실측 후 단일/다중 GPU 다르게 선택 (`gpu-partition-mode-sweep`)

- 분류: `measurement`
- 병목: `communication`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [docs/mi355x_partition_modes.md · Single physical GPU: throughput by mode](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/docs/mi355x_partition_modes.md)
- 효과: claim: 단일 GPU CPX/NPS1 +9.8 %, 4 GPU 에서는 -31 %; source: docs/mi355x_partition_modes.md; conditions: MI355X, 512x512 fp32, compile
- 학습에 쓰는 법: 작은 모델이 GPU 하나를 다 못 채우면 GPU 분할(MIG/CPX) 또는 GPU당 여러 프로세스로 채우고, 다중 GPU DDP에서는 통째로 쓴다.
- 함정: 작은 데이터셋에선 rank 당 스텝 수가 너무 적어 강한 확장 착시가 생긴다고 문서가 명시.

