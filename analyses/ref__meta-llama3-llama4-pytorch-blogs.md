# ref/meta

- URL: https://arxiv.org/abs/2407.21783
- commit: `0`
- relevance: core

## 개요

Meta 공개 문서(Llama 3 논문 3.3 인프라, Llama 4 블로그, PyTorch 블로그 Float8+FSDP2·Async TP)의 코드 없는 기법 모음.

## 속도 주장

| 인용 | 하드웨어 | 규모 | 값 |
|---|---|---|---|
| 8,192 | 8 | 1 | 16 | 64 | 8,192 | 32 | 16M | 430 | 43% | H100 80GB | Llama 3 405B, 8192 GPU, TP8 PP16 DP64 | 43 % MFU |
| while pre-training our Llama 4 Behemoth model using FP8 and 32K GPUs, we achieved 390 TFLOPs/GPU | 32K GPU | Llama 4 Behemoth | 390 TFLOPs/GPU |
| 70B | 956 | 1430 | 50% | H100 | Llama3 70B, seq 8K | 1.5 x speedup |

## 기법

### parallelism-dim-ordering-bandwidth — 4D 병렬 순서 [TP, CP, PP, DP(FSDP)] — 대역폭이 가장 필요한 축을 가장 안쪽(서버 안 NVLink)에

- 분류 `parallelism-model`, 병목 communication, network-bandwidth
- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.2 Parallelism for Model Scaling, Table 4](https://arxiv.org/abs/2407.21783)
- 효과: 16K H100 에서 BF16 MFU 38-43% (Table 4)
- 학습에 쓰는 법: 병렬 축 배치는 통신량 큰 순서대로 안쪽 링크에.

### pp-stage-layer-balancing — PP 첫·마지막 스테이지에서 트랜스포머 층 하나씩 빼서 임베딩·출력층 메모리·계산 균형, 마이크로배치 수 N 을 스테이지 수와 무관하게

- 분류 `parallelism-model`, 병목 load-imbalance, memory-capacity
- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.2 Pipeline parallelism improvements](https://arxiv.org/abs/2407.21783)
- 효과: 불필요 텐서 즉시 해제와 함께 8K 토큰 사전학습을 활성화 재계산 없이 (405B)
- 학습에 쓰는 법: PP 끝단 불균형 해소.

### cp-allgather-kv — 문맥 병렬은 링 대신 K/V all-gather, 시퀀스를 2×CP 조각으로 나눠 인과 마스크 부하 균형(GQA라 K/V 작음)

- 분류 `parallelism-model`, 병목 communication, load-imbalance
- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.2 Context parallelism](https://arxiv.org/abs/2407.21783)
- 학습에 쓰는 법: 128K 문맥 학습.

### fp32-grad-reduce — 마이크로배치 간 기울기 누적과 FSDP reduce-scatter 를 FP32 로

- 분류 `precision`, 병목 numerical-drift
- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.2 Numerical stability](https://arxiv.org/abs/2407.21783)
- 학습에 쓰는 법: 대규모 DP 에서 bf16 누적 오차 방지.

### collective-flight-recorder — NCCL flight recorder(집합 통신 링버퍼 기록) + 온라인 설정 변경 추적 + 느린 랭크 탐지로 멈춤 원인 빠르게 찾기

- 분류 `diagnose`, 병목 straggler, gpu-idle
- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.4 Reliability](https://arxiv.org/abs/2407.21783)
- 효과: 54일 동안 계획 외 중단 419회(78% 하드웨어, GPU 30.1%, HBM3 17.2%)에도 유효 학습 시간 90% 이상, 수동 개입 3회 (16K H100)
- 함정: 한낮 온도로 처리량 1-2% 일변동, 동기 전력 변동 수십 MW
- 학습에 쓰는 법: 큰 작업의 행(hang)·느림을 랭크 단위로 지목.

### fp8-weight-allgather — FSDP2 가중치 all-gather 자체를 float8 로 + 모든 층 amax 를 한 번에 stack 해 스케일 사전계산(precompute_float8_dynamic_scale_for_fsdp)

- 분류 `low-precision-training`, 병목 communication, compute-bound
- 근거: [https://pytorch.org/blog/training-using-float8-fsdp2/ · Float8 + FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/)
- 효과: float8 all-gather 로 연산 FP8 이득 위에 ~5% 추가 (H100 128-512 GPU)
- 함정: tensorwise 스케일, 어텐션은 bf16 유지
- 학습에 쓰는 법: FSDP 통신량 절반.

### copy-engine-collective-matmul-decompose — Async TP — all-gather+matmul 을 피어별 조각 matmul 로 쪼개고 전송은 SymmetricMemory + cudaMemcpyAsync(복사 엔진, SM 0개), 두 스트림 교대로 웨이브 양자화 손실 상쇄

- 분류 `communication-overlap`, 병목 communication, gpu-idle
- 근거: [https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487 · Async TP](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)
- 효과: Llama3 8B 정방향 ~29%, 70B ~20%, 종단 ~8% (64 H100, NVSwitch, 노드 안)
- 함정: 큰 matmul 에서만 이득, 노드 내 한정
- 학습에 쓰는 법: TP 통신을 SM 을 뺏지 않고 숨김.

## 메모

- MetaP(층별 LR·초기화 스케일 설정)는 Llama 4 블로그에 이름만 공개, 세부 없음.
