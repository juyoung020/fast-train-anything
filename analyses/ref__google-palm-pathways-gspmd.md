# 참고 문서: PaLM · Pathways · GSPMD
출처: https://arxiv.org/abs/2204.02311 , https://arxiv.org/abs/2203.12533 , https://arxiv.org/abs/2105.04663
- PaLM 540B: 6144 TPU v4 / 2 포드, 포드당 3072칩에 "12-way model parallelism and 256-way fully sharded data parallelism", 포드 간 2-way DP(Pathways). 호스트 쌍당 스텝마다 약 1.3 GB 기울기, 총 "81 Tbps" 버스트 → 작은 청크·다중 흐름으로 DCN 혼잡 완화.
- MFU 46.2%, HFU 57.8% (GPT-3 21.3%, Gopher 32.5%, MT-NLG 30.2% 와 비교).
- 병렬 어텐션+MLP 블록 "roughly 15% faster training speed at large scales".
- 비트 결정성: 어느 체크포인트에서 재시작해도 동일. 손실 급등 시 약 100 스텝 전 재시작 + 200~500 배치 건너뜀.
- Pathways: 비동기 분산 dataflow, gang-schedule, 2048 TPU SPMD 에서 "~100% accelerator utilization", 16단 파이프라인도 비슷한 처리량.
- GSPMD: 주석 기반 자동 분할, "50% to 62% compute utilization on up to 2048 Cloud TPUv3 cores", 최대 1조 파라미터.
연결 기법: pod-level-dp-chunked-dcn-flows, parallel-transformer-block, restart-before-spike-skip-batches, bit-determinism-test, single-controller-async-dataflow, annotation-driven-spmd-partitioning
