# Bruce-Lee-LY/cuda_hgemm — Ampere 텐서코어 HGEMM 단계별 (WMMA vs mma PTX)

## 개요
FP16 HGEMM을 WMMA API와 mma.sync PTX 두 갈래로, naive → base → 뱅크 충돌 제거(WMMA 패딩 / PTX 순열) → cp.async → pg2s(전역→smem 이중 버퍼) → ps2r(smem→레지스터 이중 버퍼) → stage2/3/4(다단)로 쌓는다. 256~16384 크기에서 cuBLAS 95% 이상을 주장(RTX 3090, A100, A6000). 단 FP16 누산.

## 속도 주장
| 주장 | 조건 |
|---|---|
| cuBLAS 대비 95% 이상, 일부 크기 추월 | 256~16384, FP16 입출력·누산 |

## 기법 (레지스터·메모리 계층 순)
1. **multistage-async-copy-pipeline**: 스레드당 16B `cp.async.cg ... L2::128B` (L1 우회 + L2 128B 프리페치), K_STAGE=3 링, commit_group/wait_group.
2. **smem-swizzle-bank-conflict**: smem 행 32 half(64B) 기준, 행 번호로 16B 청크 위치를 순열 → ldmatrix 8행 읽기가 다른 뱅크. WMMA판은 패딩.
3. **tensor-core-mma-fragments**: `ldmatrix.x4.m8n8.b16` + `mma.sync.m16n8k16`. 블록 256x128, 워프 64x64, 워프당 4x8 mma 타일, 누산기 RC[4][8][2] (uint32 = half2).
4. **register-double-buffer-ps2r**: RA/RB[reg_load_idx] 2단.
5. **serpentine-mma-order**: `j_s = (i%2) ? (N-j-1) : j` — README의 "Right Left Right Left".
6. **l2-tile-rasterization-swizzle**: grid(16, M/256, N/(128·16)), z 짝홀로 행 방향 뒤집기.

## 반면교사
FP16 누산을 FP32 누산 cuBLAS와 비교. 학습용이면 `.f32` 누산판으로 다시 재야 한다.

## 학습에 쓰는 법
Ampere 소비자 GPU(30xx·A6000)에서 BF16/FP16 정책망 GEMM을 직접 짤 때, Hopper 전용 TMA/wgmma 없이 갈 수 있는 상한 구조.

## 출처
- https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu
- https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/common/ptx.h
- https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/README.md
