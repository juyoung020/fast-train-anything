# ByteDance-Seed/Triton-distributed — 분산 겹치기를 컴파일러 원시연산으로

## 개요
Triton 3.7 out-of-tree 플러그인. `triton_dist.language` 가 `rank/num_ranks/symm_at`, `wait/consume_token/notify`, NVSHMEM 장치 함수 전부(`putmem_signal_nbi_block` 등)를 Triton 커널 안에 연다. 그 위에 TP(AG+GEMM, GEMM+RS, GEMM+AR), EP(all-to-all, 저지연 a2a), SP(Ulysses, AG attention), 분산 flash-decode, MegaTritonKernel, FlashComm(CUDA/CuTeDSL EP 라이브러리), LittleKernel(새 DSL)이 있다. 논문 TileLink(MLSys25).

## 속도 주장
| 항목 | 값 | 조건 |
|---|---|---|
| Qwen3-32B 디코드 | eager 49.69 / cudagraph 10.80 / mega 7.41 ms | 8xH800 TP8, bs1 |
| Qwen3-8B 디코드 | 5.49 → 3.33 ms | 같음 |
| EP dispatch (SM90 prefill M=4096) | 1.345 ms, NVLink 149–152 GB/s | 4 GPU, 256E top8 |
| SM100 vs SM90 | dispatch 2.39배, combine 2.28배 | 같음 |
| MXFP8 dispatch | 행 14,336→7,424 B | H=7168 |

## 기법
- **wait + consume_token**: 지속형 GEMM 의 각 타일이 필요한 랭크 범위 플래그를 `dl.wait(...,"gpu","acquire")` 로 기다리고, 반환 토큰을 텐서 설명자에 묶어 컴파일러가 적재를 앞당기지 못하게 한다.
- **swizzle**: `threadblock_swizzle_allgather_gemm_kernel` 로 자기 조각부터 계산(Flux 와 같은 원리).
- **FlashComm**: 대상 랭크별 토큰 중복 제거 dispatch, 가중 zero-copy combine, 커널 안 MXFP8 양자화, 고정 버퍼 청크 EP(`EPChunkPlanner`), Dispatch+FC1 / FC2+Combine 지속 메가커널.
- **비용 모델**: sysfs NIC 속도·NVLink 전망으로 reduce-scatter 시간 추정.

## 학습에 쓰는 법
MoE 학습에서 dispatch 를 FP8 로 줄이고 고정 버퍼 청크로 OOM 을 막는다. TP 학습 GEMM 을 Triton 겹치기 커널로 교체. RL 롤아웃 디코드는 메가커널.

## 반면교사
- 기본 브랜치는 Triton 3.7 전용, Ascend 는 3.4 브랜치 — 버전 고정이 강하다.

## 출처
- https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/primitives.md
- https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/allgather_gemm.py
- https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/flashcomm/index.rst
- https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/getting-started/megakernel/megakernel.md
