# deepseek-ai/DeepInfer — DeepSeek 운영 추론 프레임워크

## 개요
V4.1-Flash 운영 추론(SM100, Ascend 950). vLLM 기반에서 출발, C++ 스케줄러·엔진(csrc/engine), TileLang 커널 다수, FlashMLA/DeepGEMM/DeepEP/TileKernels/DeepSelect 사용. `doc/inference_deployment_qa.md` 가 운영 설계 수치의 보고.

## 속도·운영 수치 (QA 문서)
| 항목 | 값 |
|---|---|
| EPLB moe_lb | 프리필 1.074(EP4)·1.045(EP2), 디코드 1.090 |
| 부하 분산 전체 | 완전 균형 오프라인 벤치의 약 80% |
| 가변 길이 검증 | 검증 토큰 5→3.2~4.4, 랭크당 60 동시 +5.4%, 96 동시 +11.0%, 16 동시 −1.5% |
| SWA bounded replay | 프리필 총 계산 거의 절반 |
| KV 저장 | 3FS 약 100 PiB, 10+2 EC, TTL 에이전트 3일·챗 7일 |
| 병렬 | 프리필 EP/DP 2~8(최소), 디코드 EP/DP 64~128(Wide-EP), TP·CP 미사용 |

## 기법
1. **제로 오버헤드 스케줄러(overlap-cpu-schedule-gpu-forward)**: GPU forward(N)·sample(N) 동안 CPU 가 post-process(N−1)→launch_sample(N)→schedule(N+1)→launch_forward(N+1). 진행 중 프리필 청크를 캐시 길이로 간주, 마지막 청크는 샘플 토큰을 장치 입력으로 첫 디코드에 직접 넘김. 신뢰도가 아직 없으면 CPU 는 총 예산만, 요청별 길이는 GPU TileLang 커널(누적곱·전역 정렬·scatter)이 핀 버퍼에 기록.
2. **동기화 금지 가드(forbid-cuda-sync-guard)**: `forbid_cuda_sync()` = `torch.cuda.set_sync_debug_mode('error')`. 스레드별 스택 중재기로 중첩·교차 스레드에서도 새지 않게(테스트로 옛 구현의 누수 시나리오를 고정).
3. **배치 불변 추론(batch-invariant-kernels)** + 고정 seq_seed 결정적 샘플링.
4. **신뢰도 기반 가변 길이 검증(confidence-scheduled-verification)**: 신뢰도 헤드가 초안 토큰별 수락 확률 예측 → 측정 처리량 곡선으로 기대 유효 처리량 최대 접두만 검증.
5. **SWA bounded replay(swa-bounded-replay)**: 위치 i 쿼리는 max(s, i−127)..i 만 보고 마지막 128 토큰만 재생 → 재계산 상수 비용. 적중 정책: 블록 캐시로 L1, SWA 없으면 한 블록(128) 물러나 재계산. 최대 적중 L−134.
6. **비용모델로 청크 크기 풀기(cost-model-solved-chunk-size)**: 이차 cost(q,c) 를 시간 예산(ns)으로 풀어 q ≤ 32,768, 예산은 DP 그룹 all-reduce MIN. 4개 길이 계층(<16K/16–64K/64–256K/≥256K)별 엔진 수 동적 재분배. 프리필 엔진은 남은 시간으로 다음 배치를 당겨 와(pull) 준비를 현재 스텝과 겹침.
7. **락프리 공유메모리 브로드캐스트(lock-free-shm-broadcast-ring)**: `/dev/shm` 링(2의 거듭제곱) + 랭크별 `std::atomic<size_t>` 커서, release/acquire, `__builtin_ia32_pause`/`yield` 스핀.
8. **CUDA Graph 버킷(padded-shape-bucket-cudagraph)**: `build_graph_batch_sizes(max, interval)`, 패딩 시퀀스 메타로 캡처, 샘플링·검증도 그래프에. `MappedHostMemoryTensor` 로 UVA 핀 호스트 버퍼를 커널이 직접 씀(D2H 복사 없음).
9. **GDR 스왑인(gdr-rdma-swap-in)**: 잘게 쪼개진 KV 블록 H2D 는 복사 엔진이 비효율 → RDMA NIC 로 PCIe 포화, SM 미사용, 층별 forward 와 겹침.
10. **Engram 호스트 오프로드(deterministic-address-host-offload)**: 어휘 축 샤딩(ENP), 각 랭크 1/ENP 를 호스트 메모리(RDMA 등록)에 두고 forward 시작에 단방향 RDMA 읽기.
11. EPLB 가중치 셔플: 노드 내 GPU IPC, 노드 밖 NCCL batched P2P, 송신자-수신자 결정적 짝짓기.
12. FP4: 메인 KV per-16 e4m3, 인덱서 KV·라우팅 전문가 MXFP4(per-32 ue8m0).

## 반면교사
- CP: DP 대비 최대 5% 느리고 EP 균형 악화. TP: 통신 과다.
- Mega MoE 는 EP>32 디코드에서 메모리 병목이 풀린 뒤 통신·동기화 비용이 커져 정체.

## 학습에 쓰는 법
RL 롤아웃 엔진 설계: 비동기 스케줄, 동기화 금지 가드로 CI, 배치 불변으로 학습-추론 logprob 일치.

## 출처
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/tests/test_cuda_sync_guards.py
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/csrc/shm_broadcast.cpp
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/worker/cuda_graph_runner.py
