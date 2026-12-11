# NVIDIA-NeMo/Megatron-Bridge — Megatron Core 레시피 + 성능 튜닝 가이드

## 개요
NeMo LLM 학습이 옮겨 온 저장소. 코드는 Megatron Core 래퍼이고, 핵심 자산은 `docs/performance-guide.md`(800줄) — 실무 튜닝 순서.

## 속도 주장
FP8(Linear만) BF16 대비 보통 1.2~1.5x(docs/performance-guide.md). 모델별 처리량은 docs/performance-summary.md.

## 기법 (가이드 순서)
1. **FP8 이득이 작을 때 원인**: 호스트 바운드(작은 커널), Linear 비중 낮음. 작은 양자화 블록(MXFP8 1×32)일수록 오버헤드.
2. **통신 겹침**: overlap_param_gather/grad_reduce, PP+VPP면 DP 통신이 여러 마이크로배치와 겹침. TP userbuffer 겹침 — 통신 SM 기본 16, GEMM-RS 4분할, `CUDA_DEVICE_MAX_CONNECTIONS=1`. CP는 p2p(완전 겹침)/a2a(겹침 불가)/a2a+p2p(큰 CP).
3. **통신 정밀도**: BF16 기울기 reduce, FP8 파라미터 gather. DP≥128 링에서 BF16 주의.
4. **호스트 오버헤드·지터**: 마이크로배치 키우기·불필요한 TP/CP 줄이기 → 수동 GC 정렬 → CUDA Graph(정적 shape) → numactl CPU/메모리 바인딩.
5. **메모리**: 활성 CPU 오프로드, `TORCH_NCCL_AVOID_RECORD_STREAMS=1`, `NCCL_NVLS_ENABLE=0`.
6. **시퀀스 패킹**: 패딩 FLOP·DP 낙오자 제거.
7. **데이터로더 초기화**: fast_cache_load(존재 검사·랭크 배리어 생략), defer_npy_index_mmap, 멀티스레드 캐시 빌드.
8. **GPU 클럭**: vboost.

## 반면교사
환경변수 하나로 겹침이 조용히 깨짐; 시작 시 랭크 간 배리어·파일 검사로 수 분 낭비.

## 학습에 쓰는 법
"FP8/커널 최적화가 안 먹히면 호스트 바운드부터" — RL 학습 튜닝 순서로 그대로 쓸 수 있는 체크리스트.

## 출처
- https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md
- https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/src/megatron/bridge/training/comm_overlap.py
