# Dao-AILab/flash-attention 분석

## 개요
FlashAttention 공식 저장소. FA2(`csrc/`, Ampere), FA3(`hopper/`, H100: TMA·wgmma·FP8), FA4(`flash_attn/cute/`, CuTe DSL, Blackwell TMEM). 정확한 어텐션을 O(N) 메모리로 계산하고 텐서코어 사용률을 최대화하는 요령의 집합. 읽은 커밋 `b4a674a`.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 학습 3-5배, A100 225 TFLOP/s(MFU 72%) | README.md | GPT 전체 모델, 융합 레이어 포함 |
| 메모리 10배(2K)·20배(4K) 절감 | README.md | 표준 어텐션 대비 |
| FA3 H100 FP16 그림 | assets/flash3_fp16_fwd.png | 본문 수치 없음 |

## 기법
1. **온라인 softmax** (`hopper/softmax.h`) — `exp2f(x*scale_log2 - max_scaled)` 로 FFMA 하나 + MUFU.EX2, 행 통계는 `quad_allreduce_`(4스레드 셔플). LSE 를 저장해 역전파에서 P 재계산.
2. **워프그룹 간 교대** (`mainloop_fwd_sm90_tma_gmma_ws.hpp::warp_scheduler_barrier_*`) — 명명 배리어로 WG0 GEMM → WG1 GEMM 순서 강제, 한쪽 softmax 동안 다른 쪽이 텐서코어 사용.
3. **워프그룹 내 겹치기** (`fwd_step`):
   ```cpp
   // gemm0 for iter n_block, gemm1 for iter n_block + 1, and softmax for iter n_block.
   flash::gemm<true, -1>(tiled_mma_qk, tSrQ, tSrK(...), tSrS);
   flash::gemm<false, -1>(tiled_mma_pv, tOrP, tOrV(...), tOrO);
   warp_scheduler_barrier_arrive();
   warpgroup_wait<1>();   // QK 만 기다리고 softmax, PV 는 비행 중
   ```
   headdim>128 은 레지스터 압박으로 O 재스케일을 GEMM 전으로(`RescaleOBeforeGemm`).
4. **FP8** — wgmma FP8 은 K-major 만 → V 를 smem 에서 LDSM.T + 바이트 퍼뮤트 + STSM 으로 전치, P 레지스터 퍼뮤트(`permute_Cregs_fp8`).
5. **FA4 exp2 에뮬레이션** (`cute/softmax.py::apply_exp2_convert`) — `ex2_emu_freq` 비율로 일부 exp2 를 FMA 다항식(`ex2_emulation_2`, 2개씩)으로. Blackwell 에서 MUFU 가 병목이 된 것을 FMA 파이프로 분산.
6. **FA4 조건부 재스케일** (`update_row_max`, `rescale_threshold`) — max 상승이 임계 미만이면 O 재스케일 생략. "Note [Low Precision Scaling]": P 를 2^max_offset 로 키워 저정밀 형의 상위 코드 활용, 단 포화 버그(#2716) 주의.
7. **분할 KV 휴리스틱** (`heuristics.h::num_splits_heuristic`) — 최고 효율의 85% 를 내는 최소 분할 수. SM 이 거의 차면 KV 헤드가 L2(50MB)를 넘을 때만 분할. 결합은 `flash_fwd_combine_kernel.h`.
8. **GQA 패킹** (`should_pack_gqa`) — 타일 채움 효율 비교 0.9 기준.
9. **LPT + L2 스위즐 스케줄러** (`tile_scheduler.hpp`) — 긴 타일 우선, K·V 32MB 가 L2 에 들어가는 구역 단위.
10. **마스크 반복 분리** — 마스크 필요한 블록만 `mask_fn`·inf 검사.
11. **역전파 재계산 + dQ FP32 누산** (`flash_bwd_*`), D=rowsum(dO∘O) 사전계산 커널.

## 검증·측정
`tests/cute/test_flash_attn.py` 등: FP32 참조와 비교해 오차가 PyTorch 저정밀 구현 오차의 배수 이내인지 판정. `benchmarks/` 로 TFLOP/s.

## 반면교사
- 저정밀 P 스케일 + 지연 max 조합에서 상위 확률 포화로 출력 축소(#2716).
- 스케줄러 배리어를 모든 설정에 켜면 손해 — 조건부(UseSchedulerBarrier).

## 학습에 쓰는 법
- 트랜스포머 정책·세계모델은 FA 를 바로 쓴다(가변 길이 varlen API 로 패딩 제거).
- 커스텀 융합 커널: "GEMM 비동기 발행 → 원소별 연산 → wait" 겹치기, 셔플 리덕션, 통계만 저장하고 재계산.

## 출처
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/README.md
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/softmax.h
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/heuristics.h
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/tile_scheduler.hpp
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/softmax.py
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/flash_fwd_sm100.py
