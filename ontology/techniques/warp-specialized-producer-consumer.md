# 워프그룹을 역할별로 나눔 — TMA 적재 워프 + QK GMMA·softmax 워프그룹 + PV GMMA 워프그룹 (`warp-specialized-producer-consumer`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `latency-bound`, `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 5개

다른 이름: TMA 비동기 적재 + mbarrier full/empty 링 버퍼 + 생산자/소비자 워프그룹 분리 / Triton TensorDescriptor(TMA) 로드/스토어 + warp_specialize K 루프 + 설정 사전 가지치기 / tcgen05 Blackwell matmul — 파이프라이닝 → 워프 특화 → 2-SM MMA → 지속 커널 단계별 / 생산자 워프(TMA 적재)·MMA 발행 워프 분리 + 단계별 mbarrier 패리티 다단 파이프라인(sm90/sm100) / 워프그룹을 역할별로 나눔 — TMA 적재 워프 + QK GMMA·softmax 워프그룹 + PV GMMA 워프그룹

## 사례

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [emerging_optimizers/triton_kernels/syrk.py · matmul_tma_set_block_size_hook](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py), [emerging_optimizers/triton_kernels/syrk.py · prune_invalid_configs](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/triton_kernels/syrk.py)
- 학습에 쓰는 법: Hopper 이상에서 Triton 커널이 TMA 비동기 복사와 생산자/소비자 워프 분리를 쓰도록 해 메모리 대기를 숨긴다.
- 함정: 디스크립터 block_shape 는 autotune pre_hook 에서 타일 크기에 맞춰 설정해야 함
- 함정: tl.assume(pid_m >= 0) 같은 컴파일러 힌트로 인덱스 계산 단순화

```
for tm in (64, 128, 256) for tn in (64, 128, 256) for tk in (64, 128, 256)
for gm in (2, 4, 8) for nw in (4, 8) for ns in (2, 3, 4)
nargs["a_desc"].block_shape = [TILE_K, TILE_M] if TRANS else [TILE_M, TILE_K]
```

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/kernels/xqa/mha_sm90.cu · kernel_mha (warpIdx.z == 0 / 1 / 2)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu)
- 학습에 쓰는 법: sm90 이상에서 메모리 바운드 커널은 적재 전담 워프와 계산 워프를 분리해 TMA 대기와 계산을 겹친다
- 함정: 공유메모리 배리어(생산자-소비자)로 단계를 넘겨야 하며, 레지스터 예산을 역할별로 다르게 써야 occupancy 를 지킨다

```
__launch_bounds__(128 * 3, headElems* ctaNbQHeads <= 128 * 16 ? 3 : 2)
auto const warpIdx = getWarpIdx(uint3{128, 1, 3});
if (warpIdx.z == 0) { ... gmma::mma_async_shmA ... }
else if (warpIdx.z == 1) { ... }
else { assert(warpIdx.z == 2); /* Q/K/V loader warps */ }
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [02_matmul_sm100/README.md · v3 pipelining 914 / v4 warp specialization 1053 / v5 2-SM MMA 1169 / v6 persistent 1273](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/README.md), [02_matmul_sm100/matmul_v4.cu · 워프 특화 커널](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/matmul_v4.cu)
- 효과: claim: v2b 721 → v7c 1326 TFLOPS; source: 02_matmul_sm100/README.md; conditions: B200 BF16 4096^3
- 학습에 쓰는 법: Blackwell에서 학습 GEMM을 직접 짤 때 단계별로 무엇이 몇 % 주는지의 지도
- 함정: TMA 16B 스위즐 → 128B 스위즐만으로 255 → 699 TFLOPS(v1→v2) — 스위즐 폭이 가장 큰 단일 요인
- 함정: mbarrier/tmem 오류는 런타임 오류 대신 launch failure로 나타남

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [h100/matmul/matmul_12.cuh · matmulKernel12 (wg_idx==0 생산자, expect_bytes, wait(&empty[qidx], p))](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- 학습에 쓰는 법: 정책망 큰 GEMM·어텐션 커널 직접 작성 시 적재와 텐서코어 계산을 다른 워프그룹이 맡아 HBM 지연을 숨긴다
- 함정: 64열 넘는 타일은 2D TMA가 안 되어 3D 텐서맵(64, row, col/64)으로 나눠야 함(코드 주석: 문서화 안 됨)
- 함정: 위상 비트 p를 링이 한 바퀴 돌 때마다 뒤집지 않으면 교착
- 함정: 생산자는 스레드 1개(tid==0)만 TMA 발행, 나머지는 놀게 둔다

```
if (qidx == QSIZE) { qidx = 0; p ^= 1;}
wait(&empty[qidx], p);
expect_bytes(&full[qidx], (BK*BN+BK*BM)*sizeof(bf16));
load_async(&sA[qidx*BK*BM], &tensorMapA, &full[qidx], block_k_iter*BK, num_block_m*BM);
```

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py · linear_cross_entropy_fwd_mainloop_sm100](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py)
- 학습에 쓰는 법: 은닉×어휘 투영과 온라인 logsumexp 를 한 커널에서 텐서코어 대기 없이 돌린다
- 함정: 어휘 타일이 여러 개면 단계 수를 2로 제한(effective_num_stages) — TMEM 누산기 재사용 대기 때문
- 함정: 2-CTA 클러스터에서 가중치 타일을 BLOCK_N/2 씩 나눠 적재

```
if tx < 32:
    T.mbarrier_wait_parity(consumed[stage], parity ^ 1)
    T.tma_copy(hidden[...], hidden_shared[stage, :, :], barrier=loaded[stage])
elif cta_id == 0 and tx < 64:
    T.mbarrier_wait_parity(loaded[stage], parity)
    T.tcgen05_gemm(hidden_shared[stage], weight_shared[stage], logits_tmem,
                   transpose_B=True, mbar=consumed[stage], clear_accum=k_tile == 0, use_2cta=True)
```

