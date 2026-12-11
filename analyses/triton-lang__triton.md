# triton-lang/triton 분석

## 개요
블록(타일) 단위 Python DSL + MLIR 컴파일러. 사용자는 블록 크기와 `tl.dot`/`tl.load` 만 쓰고, 컴파일러가 스레드 매핑·coalescing·공유메모리 스위즐·cp.async/TMA 파이프라인·mma/wgmma/tcgen05 선택·워프 특화를 한다. PyTorch Inductor·Liger·FLA·Unsloth 등 학습 커널의 기반. 읽은 커밋 `04c0c16`.

## 속도 주장
저장소 본문에 고정 수치 없음(튜토리얼이 실행 시 cuBLAS 대비 그래프 생성).

## 기법
1. **그룹 래스터** (`tutorials/03-matrix-multiplication.py`) — `GROUP_SIZE_M` 행 묶음 안에서 열 방향 순회 → L2 재사용.
2. **자동 튜너** (`runtime/autotuner.py`) — Config(BLOCK_*, num_warps, num_stages) 후보, `key` 형상별 캐시, `prune_configs_by`(perf_model/top_k/early_config_prune), 제자리 커널용 `restore_value`/`reset_to_zero`, `cache_results` 디스크 캐시.
3. **FlashAttention 튜토리얼** (`tutorials/06-fused-attention.py::_attn_fwd_inner`):
   ```python
   m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
   qk = qk * qk_scale - m_ij[:, None]
   p = tl.math.exp2(qk)             # qk_scale = sm_scale * 1.44269504
   alpha = tl.math.exp2(m_i - m_ij)
   acc = acc * alpha[:, None]
   acc = tl.dot(p.to(dtype), v, acc)
   ```
   인과 마스크는 대각 블록(STAGE 2)에만, 나머지는 마스크 없는 경로. Blackwell 에선 acc 재스케일을 반으로 나눠(split/join) 레지스터 압박 완화. TensorDescriptor(TMA) 로드, FP8 출력 경로.
4. **occupancy 기반 지속 그리드** (`tutorials/02-fused-softmax.py`) — `kernel.warmup()` 으로 `n_regs` 를 얻어 `occupancy = NUM_REGS // (n_regs*32*num_warps)`, smem 한도와 min, 그리드 = SM×occupancy, 행 루프는 `tl.range(..., num_stages=)`.
5. **2단계 부분합** (`tutorials/05-layer-norm.py`) — dW/db 를 `row % GROUP_SIZE_M` 버퍼에 `atomic_cas` 잠금으로 누적, 두 번째 커널이 최종 합.
6. **컴파일러 패스** — `Coalesce.cpp`(128비트/원소폭 벡터화), `Pipeliner/*`(소프트웨어 파이프라이닝, WGMMA·TMA store 파이프라인), `WarpSpecialization/*`(자동 분할), `AccelerateMatmul.cpp`(MMA 버전 선택), `RemoveLayoutConversions.cpp`, `F32DotTC.cpp`(FP32 dot 을 TF32 3회 등으로 분해).
7. **split-K 자동 결정** (`triton_kernels/.../opt_flags_nvidia.py::compute_split_k`) — `n_sms // grid_size`, 작은 K 회피.
8. **루프라인 도구** (`triton_kernels/roofline.py`) — proton 프로파일에서 유용 FLOP·바이트 합 / 전체 시간.

## 검증·측정
- `testing.do_bench`: 5회로 시간 추정→warmup·반복 횟수 결정, **매 반복 L2 flush**, 평균/중앙/분위수. `do_bench_cudagraph` 는 n_repeat 회를 그래프 하나로 펼침(GC 끔).
- 단위 테스트(python/test/unit), MLIR lit 테스트(test/).

## 반면교사
- 제자리 커널을 restore_value 없이 튜닝 → 결과 오염.
- autotune key 에 가변 길이를 그대로 넣으면 학습 중 재튜닝 폭발 → 버킷화.
- 잠금 기반 부분합은 FP 합 순서가 비결정적.

## 학습에 쓰는 법
보상·관측 정규화·손실 같은 원소별/행별 커널은 Triton 으로 융합하고, 블록 크기·num_warps·num_stages 를 autotune 축으로, 측정은 do_bench(L2 flush) 로.

## 출처
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/03-matrix-multiplication.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/02-fused-softmax.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/05-layer-norm.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/runtime/autotuner.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/testing.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/roofline.py
- https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/matmul_details/opt_flags_details/opt_flags_nvidia.py
