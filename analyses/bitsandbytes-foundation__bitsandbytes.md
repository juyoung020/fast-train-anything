# bitsandbytes-foundation/bitsandbytes — k비트 양자화·8비트 옵티마이저

## 개요
QLoRA 의 바닥. (1) 가중치 4비트 블록 양자화 NF4/FP4 + 이중 양자화, (2) 8비트 블록별 옵티마이저 상태(Adam·AdEMAMix·Lion 등), (3) 통합 메모리 페이지드 옵티마이저, (4) 역양자화 융합 4비트 GEMM(sm75 WMMA, sm80 mma.sync, SIMT 폴백). CUDA 핵심은 csrc/kernels.cu, csrc/gemm_4bit_*.cu.

## 속도 주장
저장소 차원 수치 없음(타일 휴리스틱 주석에 A10/A100/RTX Pro 6000 보정 기록만).

## 기법
### NF4 블록 양자화 (nf4-blockwise-quant)
`dQuantizeNF4`: 16칸 정규분포 분위수 코드북에 대한 **4단 비교 트리**(분기 4번, 탐색 없음). 경계값은 tests 의 test_normal_map_tree 가 생성. 두 값을 한 바이트에 패킹(`<<4 | `). 블록 absmax 는 CUB BlockReduce.

### 이중 양자화 (double-quant-absmax)
absmax 자체를 8비트 코드(256칸)+offset 으로. GEMM 안에서 `__ldg(&absmax_code[idx]) * __ldg(&absmax[blk>>8]) + offset` — 1KB 코드북은 read-only L1 에.

### 8비트 블록 옵티마이저 (blockwise-8bit-optimizer-state)
`kOptimizerStatic8bit2StateBlockwise` (`__launch_bounds__(256,3)`): g·state1·state2 를 CUB BLOCK_LOAD_WARP_TRANSPOSE 로 적재 → 공유메모리 분위수 표로 풀기 → Adam 갱신 → 새 블록 absmax 축약 → 다시 양자화·저장. 상태가 8바이트→2바이트/파라미터. NaN/Inf 기울기 원소는 상태를 0으로.

### 복제 공유메모리 표 (replicated-smem-table-bank-conflict)
`__shared__ float smem_quantiles1[LANES][257]`, `lane_id = threadIdx.x % LANES`: 데이터 의존 조회를 레인별 복사본과 홀수 폭(257) 으로 분산.

### 페이지드 옵티마이저 (paged-optimizer-unified-memory)
`get_paged` = cudaMallocManaged 포인터를 torch.frombuffer 로 감쌈. `prefetch_all` 은 먼저 쓰일 텐서를 마지막에 올리도록 역순 prefetch. 스파이크 때만 CPU 로 축출.

### 워프 셔플 LUT (warp-shuffle-register-lut)
레인 0–15 가 LUT 한 칸씩 레지스터에 들고 `__shfl_sync(…, byte>>4)` 로 조회. 공유메모리·상수 캐시 경쟁 없음. 중심값×스케일을 fp32 로 계산해 한 번만 bf16 반올림.

### 역양자화 융합 mma.sync GEMM (fused-dequant-mma-gemm)
- A 는 global→smem 직접, B 는 packed 4비트를 `ld.global.cs.v4.u32` (스트리밍 캐시 힌트) 로 읽어 smem 에 bf16 으로 풀어 씀.
- smem stride = K_CHUNK+8: 16바이트 정렬, 뱅크 충돌 4-way 로 제한(gcd(36,32)=4).
- `ldmatrix.x4`(A) / `ldmatrix.x2`(B) → `mma.sync.aligned.m16n8k16.row.col.f32.bf16`.
- 이중 버퍼: load_tile(k+1) 과 compute(k) 겹침. smem 은 2*(MT+NT)*(KC+8)*2B (128x128,KC64 = 72KB).

### 웨이브 기반 타일 선택 (wave-quantization-tile-select)
블록 수 < SM 수(1 웨이브 미만)면 MT 를 32 로 줄여 점유 회복(sm120), 저대역폭 sm86 tall-K 는 반대로 128x128.

## 검증
NF4 트리 경계 생성 테스트, 양자화 왕복 오차 테스트(tests/test_functional.py).

## 반면교사
중심값 bf16 선반올림 → 이중 반올림. 페이지드 옵티마이저를 상시 메모리 부족 상황에 쓰면 PCIe 왕복으로 극도로 느림.

## 출처
- https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu
- https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu
- https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_common.cuh
- https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/functional.py
- https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/optim/optimizer.py
