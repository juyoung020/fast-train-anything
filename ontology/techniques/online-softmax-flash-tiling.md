# 타일 연산(row_max·sub_row·exp2·mul_row·div_row)으로 쓴 FA3 급 어텐션, log2e*스케일 상수 접기 (`online-softmax-flash-tiling`)

- 분류: `attention-kernels`
- 병목: `activation-memory`, `instruction-throughput`, `memory-bandwidth`, `memory-capacity`, `memory-roundtrip`, `register-pressure`
- 사용 저장소: 12개

다른 이름: CE 의 온라인 softmax(2 로드 + 1 스토어), exp2 + LOG2_E / FA1 순서(바깥 K/V 타일, 안쪽 Q 타일) + m·l 온라인 재스케일 / FlashAttention-2 순전파가 출력 O와 행별 logsumexp L을 함께 저장(역전파 재계산용) / Long Softmax·Simple FlashAttention 퍼즐 — 블록 단위 온라인 max/합 / exp 대신 exp2f — A 에 log2e 를 미리 곱함 / exp2(x·scale·log2e - max) 로 온라인 softmax, 스케일에 log2e 를 미리 곱해 FFMA 하나로 / flash attention 교육용 CUDA(Q 타일 레지스터, K/V 타일 smem, 온라인 max·합)와 레지스터 스필 판 / softmax 를 2 로드 대신 1 로드 + 1 스토어(온라인 max/sum)로 — 유효 대역폭 1.5배 / 온라인 softmax — max와 정규화 합을 한 번의 읽기로(재스케일) / 온라인 softmax 타일 어텐션(행 max·sum 재스케일, exp2f(x*scale_log2 - max_scaled)) / 온라인 softmax(행 최대·합 누적 재스케일) 로 QK^T 를 HBM 에 쓰지 않는 타일 어텐션, exp2+log2e 스케일 / 타일 연산(row_max·sub_row·exp2·mul_row·div_row)으로 쓴 FA3 급 어텐션, log2e*스케일 상수 접기

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/softmax.h · Softmax::max_get_scale / online_softmax / rescale_o / scale_apply_exp2](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/softmax.h)
- 효과: claim: seq 2K 에서 10배, 4K 에서 20배 메모리 절감; source: README.md; conditions: A100, 표준 어텐션 대비
- 학습에 쓰는 법: 트랜스포머 정책·세계모델 학습에 FA 를 쓰고, 커스텀 어텐션 변형도 같은 재스케일 틀을 따른다
- 함정: 행 전체가 마스크면 max=-inf → Check_inf 분기로 NaN 방지

```
scores_scale(mi) = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);   // FFMA 1회 + MUFU.EX2
row_sum(mi) = row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);   // LSE 저장
```

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- 근거: [quack/softmax.py · softmax 커널](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/quack/softmax.py), [media/2025-07-10-membound-sol.md · NCU profile (softmax kernel)](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md)
- 효과: claim: Triton 커널(2 로드)은 DRAM 은 포화해도 유효 처리량 ~2.0 TB/s 로 2/3 수준; source: media/2025-07-10-membound-sol.md; conditions: H100
- 학습에 쓰는 법: 측정은 '읽어야만 하는 바이트/시간' 으로(유효 대역폭), 실제 DRAM 처리량만 보면 중복 로드를 놓친다
- 함정: DRAM 처리량 포화와 '유효(모델) 처리량' 은 다름 — 불필요한 재로드가 있으면 포화여도 느림

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- 근거: [kernels/attention/mha_h100/mha_h100.cu · attend_ker 소비자 루프](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/attention/mha_h100/mha_h100.cu)
- 학습에 쓰는 법: 타일 단위 프리미티브로 커스텀 어텐션 변형을 빠르게 작성

```
warp::row_max(max_vec, att_block, max_vec);
warp::mul(att_block, att_block, 1.44269504089f*0.125f);   // log2(e) * 1/sqrt(64)
warp::sub_row(att_block, att_block, max_vec_scaled);
warp::exp2(att_block, att_block);
warp::mul_row(o_reg, o_reg, max_vec_last_scaled);
warpgroup::mma_AB(o_reg, att_block_mma, v_smem[...]);
```

### [Maharshi-Pandya/cudacodes](../../analyses/Maharshi-Pandya__cudacodes.md)

- 근거: [softmax/kernels/online_1.cu · online softmax](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/softmax/kernels/online_1.cu)
- 효과: claim: 124.1ms → 88.1ms (1.39배); source: softmax/README.md; conditions: GTX 1050Ti, 1024x32768
- 학습에 쓰는 법: 정책 출력 softmax·로그 확률을 입력 2회 읽기 대신 1회로

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- 근거: [lecture_012/flash_attention.cu · flash_attention_k (B_r=8, B_c=32, d=128)](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_012/flash_attention.cu), [lecture_012/flash_attention_spilling_from_registers.cu · 스필 비교판](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_012/flash_attention_spilling_from_registers.cu)
- 학습에 쓰는 법: 긴 관측 시퀀스 어텐션 정책에서 N^2 행렬을 HBM에 쓰지 않는 구조
- 함정: 누산기 배열이 레지스터를 넘으면 로컬메모리 스필 — 별도 파일로 차이 시연

```
float l_i[B_r_over_bdy];
float m_i[B_r_over_bdy];
float O_i[B_r_over_bdy][d_over_bdx];   // 출력 누산기는 레지스터
```

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- 근거: [src/liger_kernel/ops/cross_entropy.py · liger_cross_entropy_kernel ([Online softmax] first pass)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/cross_entropy.py)
- 학습에 쓰는 법: 큰 행 softmax 손실을 한 번의 통계 패스 + 한 번의 출력 패스로
- 함정: B*T*V 가 int32 를 넘으면 program_id*stride 오버플로 → int64 변환(코드 주석)

```
# Online softmax: 2 loads + 1 store (compared with 3 loads + 1 store for the safe softmax)
m = float("-inf"); d = 0.0
```

### [srush/Triton-Puzzles](../../analyses/srush__Triton-Puzzles.md)

- 근거: [Triton-Puzzles.ipynb · Puzzle 8: Long Softmax / Puzzle 9: Simple FlashAttention](https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb)
- 학습에 쓰는 법: 긴 행 softmax를 한 번의 읽기로

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- 근거: [tests/test_attention.py · _attention_and_lse / _test_flash_forward_pass](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_attention.py), [tests/adapters.py · get_flashattention_autograd_function_triton](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py)
- 학습에 쓰는 법: 어텐션 정책 학습에서 N^2 확률 행렬 대신 L(N개)만 저장하고 역전파에서 재계산
- 함정: PyTorch판(타일 루프)과 Triton판을 같은 autograd.Function 인터페이스로 — 같은 테스트로 둘 다 검증

```
L = torch.logsumexp(S, dim=-1)
...
torch.testing.assert_close(o, o_ref, rtol=1e-2, atol=1e-2)
torch.testing.assert_close(l, l_ref, rtol=1e-2, atol=1e-2)
```

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- 근거: [csrc/selective_scan/selective_scan_fwd_kernel.cuh · kLog2e = M_LOG2E](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh)
- 학습에 쓰는 법: 반복 exp 는 상수 접기 후 exp2f(MUFU.EX2 한 명령)

```
// Multiply the real part of A with LOG2E so we can use exp2f instead of expf.
```

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- 근거: [examples/flash_attention/example_mha_fwd_bshd.py · flashattn](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/flash_attention/example_mha_fwd_bshd.py)
- 학습에 쓰는 법: 어텐션 커널 기본형

```
scale = (1.0 / dim) ** 0.5 * 1.44269504  # log2(e)
acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/06-fused-attention.py · _attn_fwd_inner](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py)
- 학습에 쓰는 법: 긴 시퀀스·큰 관측 토큰의 트랜스포머 정책 학습에서 어텐션 메모리 O(N^2)→O(N)
- 함정: exp 대신 exp2 를 쓰려면 스케일에 log2(e) 를 미리 곱해 FMA 한 번으로 합침
- 함정: 역전파는 logsumexp(M) 를 저장해 P 를 재계산해야 함

```
qk = tl.dot(q, k)
m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
qk = qk * qk_scale - m_ij[:, None]
p = tl.math.exp2(qk)                      # qk_scale = sm_scale * 1.44269504 (1/ln2)
alpha = tl.math.exp2(m_i - m_ij)
acc = acc * alpha[:, None]
acc = tl.dot(p.to(dtype), v, acc)
```

### [tspeterkim/flash-attention-minimal](../../analyses/tspeterkim__flash-attention-minimal.md)

- 근거: [flash.cu · forward_kernel](https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/flash.cu)
- 학습에 쓰는 법: 어텐션 정책의 메모리 절약 원리를 가장 짧게 이해하는 출발점
- 함정: FA1 루프 순서라 바깥 반복마다 O·m·l을 HBM에서 읽고 씀 — FA2는 Q를 바깥으로 돌려 O를 레지스터에 둔다
- 함정: 스레드 1개가 행 하나의 d차원 내적을 전부 → 텐서코어 미사용(tensorcore 브랜치 별도)

```
float row_m_new = max(row_m_prev, row_m);
float row_l_new = (__expf(row_m_prev - row_m_new) * row_l_prev) + (__expf(row_m - row_m_new) * row_l);
O[...] = (1 / row_l_new) * ((row_l_prev * __expf(row_m_prev - row_m_new) * O[...])
                            + (__expf(row_m - row_m_new) * pv));
```

