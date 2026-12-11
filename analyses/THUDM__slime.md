# THUDM/slime — 대규모 MoE RL (Megatron + SGLang)

## 개요
GLM 팀의 RL 프레임워크. 문서(docs/en/blogs/release_v0.1.0.md, docs/en/advanced/*) 가 "RL 시스템 성능을 어떻게 생각할지"를 가장 잘 정리한 자료 중 하나.

## 속도 주장
| 주장 | 조건 |
|---|---|
| 단일 샘플 디코딩 <10 → 60–70 tok/s | GLM4.5 355B-A32B, fp8+DeepEP+MTP |
| Megatron 잔여 메모리 15–18GB → 3–5GB, mem_fraction 0.7–0.8 | VMM 오프로드 + NCCL 오프로드 |
| bf16 가중치 동기화 48s (fp8 양자화 포함 100s) | GLM4.5 355B |

## 핵심 통찰
"추론 계산량은 늘릴 수 있지만 추론 지연은 늘릴 수 없다" — 최장 샘플 디코딩이 RL 반복의 상한. 따라서 (1) 디코딩 지연 자체를 줄이고(fp8, DeepEP 저지연, 투기적 디코딩), (2) KV 캐시가 넘치지 않을 최소 GPU 로 실험을 쪼개 병렬로 돌린다(넘치면 선점·재프리필로 64k 응답이 96k 비용).

## 기법
- **vmm-ldpreload-gpu-offload**: 학습·추론이 다른 프로세스라는 점을 이용해, 학습 프로세스의 cudaMalloc/cudaFree 만 LD_PRELOAD 로 VMM(가상주소 유지·물리 해제)으로 교체. 캐싱 할당자는 그대로라 단편화 없음. cudaIPC 와 비호환.
- **reloadable-nccl-group**: NCCL 버퍼(MoE 다중 그룹에서 >10GB)를 destroy_process_group 으로 버리고 재생성.
- **Megatron CPU Adam**: 학습은 파라미터의 18배+ 메모리.
- **과샘플링 부분 롤아웃**: over-sampling 16 / target 8, 완료 그룹이 차면 나머지 중단·접두사 저장. 혼합 버전 응답의 행동 분포는 토큰별 곱 → 토큰별 IS 비율.
- **분산 완전 비동기(straw)**: 노드별 CPU 생산자, 전역 배치 수집기, 완료 프리페치 상한으로 역압, 가중치 공개 때만 입장 정지.
- **비트 재현**: SGLang 결정적 추론 + Megatron deterministic + NCCL_ALGO=Ring + CUBLAS_WORKSPACE_CONFIG.

## 검증·측정
Dense·MoE CI 에서 kl 등 엄격 검사, perf/longest_sample_tokens_per_sec 감시.

## 반면교사
GPU 를 늘리면 RL 이 빨라진다는 가정. CUDAPluggableAllocator 로 할당자 전체 교체(단편화 OOM).

## 출처
- https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md
- https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/rollout-scheduling.md
- https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/reproducibility.md
- https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/speculative-decoding.md
