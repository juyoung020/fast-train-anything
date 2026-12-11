# RRZE-HPC/OSACA

## 개요
Open Source Architecture Code Analyzer. 최내곽 루프 어셈블리를 정적으로 분석: 포트 압력 처리량, 임계 경로, 루프 운반 의존(LCD).

## 기법
- `static-port-pressure-throughput`: `assign_optimal_throughput` — 여러 포트에 갈 수 있는 명령어의 부하를 최대 포트 압력이 최소가 되게 재분배. 결과 = 루프 1회 사이클 하한.
- `loop-carried-dependency-analysis`: `kernel_dg.py` — networkx DAG, `dag_longest_path(weight="latency")`, 반복 간 사이클 탐지. LCD > 처리량이면 지연 바운드 → 다중 누산기·언롤.
- `microbench-calibrated-machine-model`: ibench/asmbench/PMEvo 결과로 YAML DB.

## 학습에 쓰는 법
NEON/AVX 핫 루프의 `-S` 출력을 넣어 포트 포화·의존 사슬 확인 후 언롤 정도 결정.

## 출처
- https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/semantics/arch_semantics.py
- https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/semantics/kernel_dg.py
- https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/README.rst
