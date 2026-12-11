# P/E 혼합 코어는 OMP_SCHEDULE=dynamic, 동종 코어(AMD)는 static/auto (`omp-schedule-hybrid-cores`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- 근거: [README.md · OMP_SCHEDULE ... For Intel Core processors with P and E cores, use OMP_SCHEDULE=dynamic](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/README.md), [src/matmul.c · PRAGMA_OMP_PARALLEL_FOR](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/matmul.c)
- 학습에 쓰는 법: CPU 벡터 환경 워커를 하이브리드 CPU에서 돌릴 때 동적 분배·스레드 수 고정
- 함정: 스레드 수는 물리 코어 수(SMT면 스레드 수) — 과다하면 패킹 버퍼 경쟁

