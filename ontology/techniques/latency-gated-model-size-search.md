# MLP 깊이 먼저·너비 나중 제한 탐색, 1 CPU 스레드 p99<50 ms·max<100 ms 를 통과한 크기만 후보, 보류 시드로 평가 (`latency-gated-model-size-search`)

- 분류: `hyperparameter-optimization`
- 병목: `tail-latency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/MLP_SIZE_SEARCH.md · bounded depth-then-width search](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/MLP_SIZE_SEARCH.md)
- 학습에 쓰는 법: 추론 시간 제한이 있는 대회·실시간 제어는 지연 게이트를 먼저 걸고 그 안에서 크기 탐색.
- 함정: 시드 0/1/2 × 800 이터 — 조건부로만 384 너비 추가

