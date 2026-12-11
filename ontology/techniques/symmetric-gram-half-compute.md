# X·Xᵀ 같은 대칭 출력은 대각선 위 타일만 계산하고 레지스터 타일을 전치 저장으로 아래 삼각형 채움(GEMM 일 절반) (`symmetric-gram-half-compute`)

- 분류: `tensor-cores`
- 병목: `compute-bound`
- 사용 저장소: 3개

다른 이름: SYRK(A·Aᵀ) 커널 — 대각선 위 타일은 즉시 return, 아래 타일 결과를 전치해 위에도 저장 / X·Xᵀ 같은 대칭 결과는 대각선 한쪽 타일만 계산하고 전치해 거울 저장 / X·Xᵀ 같은 대칭 출력은 대각선 위 타일만 계산하고 레지스터 타일을 전치 저장으로 아래 삼각형 채움(GEMM 일 절반)

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/kernels/polar_express.py · XXT_kernel / XTX_kernel / ba_plus_cAA](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/polar_express.py)
- 학습에 쓰는 법: Gram 행렬·공분산·Shampoo/SOAP 전처리기처럼 대칭 곱이 핫패스면 절반만 계산.
- 함정: 타일 설정은 H100 오토튠 결과를 K별로 하드코딩(K=768 → 128x128x64, stages 4, warps 8).

```
skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
if skip_block_below_diag or skip_block_above_diag: return
...
accumulator = tl.dot(a, at, accumulator)
tl.store(c_ptrs, output, mask=c_mask)
tl.store(c_ptrs_t, output.T, mask=c_mask_t)   # mirrored
```

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [emerging_optimizers/triton_kernels/syrk.py · syrk_kernel_bf16](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py)
- 학습에 쓰는 법: Newton-Schulz·Shampoo 크로네커 인자(GGᵀ) 누적의 GEMM 절반 절약.
- 함정: TMA 는 16바이트 정렬 필요 — 행·열이 8의 배수(bf16)가 아니면 SYRK 를 건너뛰고 일반 GEMM 으로(로그 [SYRK-SKIP])
- 함정: beta≠0 이면 C 도 대칭이어야 한다(가정)
- 함정: absl 테스트 모드에선 autotune 설정을 1개로 줄여 테스트 시간 단축

```
IS_ABOVE_DIAG = pid_m * TILE_M + TILE_M <= pid_n * TILE_N
if IS_ABOVE_DIAG: return
for k in tl.range(num_tiles_k, warp_specialize=WARP_SPECIALIZE):
    x = a_desc.load([offs_row, offs_k]); y = a_t_desc.load([offs_col, offs_k])
    acc = tl.dot(x, y.T, acc=acc)
d_desc.store([offs_row, offs_col], d)
if not SKIP_UPPER_TRIANGLE: d_t_desc.store([offs_col, offs_row], d.T)
```

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/newton_schulz_triton.py · ns_line_1_kernel](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py), [dion/newton_schulz_triton.py · ns_line_2_kernel](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- 학습에 쓰는 법: Newton-Schulz·Gram 행렬·공분산(XXᵀ) 계산 FLOP 을 약 절반으로. 옵티마이저 스텝이 병목인 큰 모델에서 효과.
- 함정: Aᵀ 를 따로 만들지 않고 같은 포인터를 stride 바꿔(at_ptrs) 읽는다 — 전치 복사 없음
- 함정: 배치 오프셋은 int64 로 곱해야 함(_batch_offset). int32 곱은 큰 배치에서 오버플로 — 테스트로 고정
- 함정: fp32 입력은 ieee, bf16 은 tf32 input_precision. ROCm 은 ieee 만
- 함정: 처음 실행 시 autotune(BM 64/128 × BN 64/128/256 × BK 64/128 × stages/warps) 수 분 소요

```
skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
if skip_block_below_diag or skip_block_above_diag: return
for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    a = tl.load(a_ptrs, mask=...); at = tl.load(at_ptrs, mask=...)
    accumulator = tl.dot(a, at, accumulator, input_precision=INPUT_PRECISION)
tl.store(c_ptrs, output, mask=c_mask)
tl.store(c_ptrs_t, output.T, mask=c_mask_t)   # 거울
```

