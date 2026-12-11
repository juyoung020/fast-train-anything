# 명령어별 실행 포트 후보에 부하를 최적 분배해 루프 1회 최소 사이클(처리량 하한) 예측 (`static-port-pressure-throughput`)

- 분류: `diagnose`
- 병목: `compute-bound`, `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/OSACA](../../analyses/RRZE-HPC__OSACA.md)

- 근거: [osaca/semantics/arch_semantics.py · ArchSemantics.assign_optimal_throughput](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/semantics/arch_semantics.py), [osaca/data/spr.yml · 명령어 형태별 port_pressure·latency](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/data/spr.yml)
- 학습에 쓰는 법: SIMD 보상·동역학 루프의 어셈블리를 넣어 포트 병목(FMA 포트 포화 vs 로드 포트)을 정적으로 확인
- 함정: 최적 스케줄 가정 — 프런트엔드·메모리 미스는 반영 안 됨(L1 적중 가정)
- 함정: 모르는 명령어가 있으면 전체 처리량 출력을 거부(--ignore-unknown은 0 사이클로 처리)

