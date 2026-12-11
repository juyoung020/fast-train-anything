# 출력이 적은 긴 축소를 두 단계(부분합 → 최종합)로 쪼개 SM을 채움 (`split-reduction-two-stage`)

- 분류: `kernel-structure`
- 병목: `communication`, `load-imbalance`, `lock-contention`, `low-occupancy`, `memory-bandwidth`
- 사용 저장소: 4개

다른 이름: RMSNorm 역전파 dW 를 SM 수 만큼 프로그램별 부분합(rows_per_program) 후 합산 / 기울기 열 합을 GROUP_SIZE_M 개 부분 버퍼에 잠금(atomic_cas)으로 누적 후 2단계 커널로 최종 합 / 작은 배치(행 1개)·긴 축(128256 어휘)은 한 행을 여러 블록으로 쪼개 축약(split-N) / 출력이 적은 긴 축소를 두 단계(부분합 → 최종합)로 쪼개 SM을 채움

## 사례

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [04_softmax/README.md · Naive softmax (split) M=1 N=128256](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/04_softmax/README.md)
- 효과: claim: PyTorch 31.74 us → 11.26 us (2.8배); source: 04_softmax/README.md; conditions: M=1, N=128256
- 학습에 쓰는 법: 배치 1 추론·큰 행동 공간 softmax에서 행 하나를 여러 SM에 나눈다
- 함정: M=8192에서는 split이 2배 느림 — 행 수가 SM을 채우면 쪼개지 말 것
- 함정: 온라인 softmax + split은 느린 atomicCAS 필요
- 함정: max 초기값은 -INFINITY 대신 -FLT_MAX(NaN 방지)
- 함정: FP32 atomic max는 부호 처리한 int atomicMax로

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- 근거: [src/liger_kernel/ops/rms_norm.py · _rms_norm_backward_kernel (rows_per_program, sm_count)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rms_norm.py)
- 학습에 쓰는 법: atomic 없이 SM 수 만큼의 부분합 → 작은 최종 합으로 결정적 리덕션

```
sm_count = torch.cuda.get_device_properties(X.device).multi_processor_count
row_start = row_block_id * rows_per_program
tl.store(dW_ptr + row_block_id * dW_row_stride + col_offsets, dW_row, mask=mask)
# 호스트에서 _dW.sum(dim=0)
```

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/config.py · split_reductions / triton.cooperative_reductions / split_reductions_as_grid](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- 학습에 쓰는 법: 전체 배치 손실 합·기울기 노름처럼 출력 1개 축소는 2단계 또는 협력 축소로
- 함정: 축소 순서가 바뀌어 결과가 비트 단위로 달라진다(분산·기울기 노름 재현성)
- 함정: half/bf16 분산은 크기에 따라 two-step 과 Welford 를 나눠 씀(use_two_step_variance_threshold 32768) — 학습 기울기가 누산 순서에 민감

```
split_reductions = os.getenv("TORCHINDUCTOR_SPLIT_REDUCTIONS", "1") == "1"
# For small output size reductions uses cross thread-block synchronization to gain more parallelism
cooperative_reductions = (...)
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/05-layer-norm.py · _layer_norm_bwd_dx_fused / _layer_norm_bwd_dwdb](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/05-layer-norm.py)
- 학습에 쓰는 법: 배치 축으로 파라미터 기울기를 모을 때 전역 atomic 경합 대신 그룹 부분합 + 최종 리덕션
- 함정: 잠금 순서가 비결정적이라 FP 합 순서가 실행마다 달라짐(비트 재현성 깨짐)

```
lock_id = row % GROUP_SIZE_M
while tl.atomic_cas(Lock, 0, 1) == 1: pass
... partial_dw += tl.load(DW) ...
tl.atomic_xchg(Lock, 0)
```

