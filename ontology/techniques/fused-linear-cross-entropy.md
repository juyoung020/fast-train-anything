# 출력 투영(LM 헤드)을 청크 안에서 수행하며 청크별 교차 엔트로피 합산, CE 함수만 컴파일 (`fused-linear-cross-entropy`)

- 분류: `kernel-fusion`
- 병목: `activation-memory`, `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 5개

다른 이름: LM 헤드 matmul + CE 를 토큰 청크 단위로 — 청크 로짓만 만들고 즉시 손실·기울기 계산, 로짓 버퍼 재사용 / LM 헤드 matmul 과 교차 엔트로피·로그확률을 한 커널에서(로짓 텐서 미생성) / 은닉→어휘 투영을 어휘 타일별로 하며 온라인 logsumexp 통계만 누적(전체 로짓 미생성) / 정답 로짓은 인덱스 내적, logsumexp 는 matmul 타일 안에서 즉석 축약(로짓 미생성) / 출력 투영(LM 헤드)을 청크 안에서 수행하며 청크별 교차 엔트로피 합산, CE 함수만 컴파일

## 사례

### [apple-aiml-research/ml-cross-entropy](../../analyses/apple-aiml-research__ml-cross-entropy.md)

- 근거: [cut_cross_entropy/cce_lse_forward.py · _cce_lse_forward_kernel](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_lse_forward.py), [cut_cross_entropy/indexed_dot.py · indexed_neg_dot_forward_kernel](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/indexed_dot.py)
- 효과: claim: Gemma 2 2B 손실 메모리 24GB → 1MB, 분류기 헤드 학습 메모리 28GB → 1GB; source: README.md; conditions: 논문 설정
- 학습에 쓰는 법: 어휘 큰 모델에서 손실 단계 메모리를 없애 배치·시퀀스를 키운다
- 함정: |V| >> D 일 때만 메모리 절감과 속도 이득이 함께 옴

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [trl/kernels/chunked_logprob.py · _forward_kernel](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/kernels/chunked_logprob.py), [trl/kernels/chunked_logprob.py · _addmm_fp32](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/kernels/chunked_logprob.py)
- 학습에 쓰는 법: GRPO 로그확률·엔트로피를 [토큰, 어휘] 로짓 없이 계산해 큰 어휘 모델의 피크 메모리를 줄인다
- 함정: 어휘 청크 곱을 bf16 으로 반올림한 뒤 합치면 엔트로피가 수십 스텝에 걸쳐 낮아지는 편향 → addmm out_dtype=float32
- 함정: 엔트로피·top1 등 부가 출력은 constexpr 플래그로 요청 시만 계산

```
# One program per token: fold one vocabulary chunk of its logits into the running online-logsumexp statistics
new_m = tl.maximum(m, tl.max(z, axis=0))
rescale = tl.exp(m - new_m)
e = tl.where(mask, tl.exp(z - new_m), 0.0)
s = s * rescale + tl.sum(e, axis=0)
```

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- 근거: [src/liger_kernel/ops/fused_linear_cross_entropy.py · fused_linear_cross_entropy_forward (inc_factor, chunk_size, logits_storage)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/fused_linear_cross_entropy.py)
- 효과: claim: 사후학습 손실 최대 80% 메모리 절감; source: README.md; conditions: DPO/ORPO 등, Fused Linear 계열
- 학습에 쓰는 법: 큰 어휘·큰 행동 공간 정책의 로짓·손실을 청크로 쪼개 피크 메모리를 줄이고 배치를 키운다
- 함정: grad_weight 는 FP32 누산(Ampere+ 에서 addmm out_dtype) — BF16 누산은 정밀도 손실
- 함정: 청크가 너무 작으면 GEMM 효율 하락 → 청크 크기는 V/H 비로 메모리 예산에 맞춰 2의 거듭제곱

```
inc_factor = triton.cdiv(V, chunk_mem_const * H)
chunk_size = triton.next_power_of_2(triton.cdiv(BT, inc_factor))
for chunk_id in range(num_chunks):
    torch.mm(_input_chunk, weight.t(), out=logits_chunk)     # chunk x V 만
    liger_cross_entropy_kernel[(end_idx - start_idx,)](X_ptr=logits_chunk, ...)  # 로짓 자리에 기울기
    torch.mm(grad_logits_chunk, weight, out=grad_input[start_idx:end_idx])
    torch.addmm(grad_weight, grad_logits_chunk.t(), _input_chunk, out=grad_weight)
```

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- 근거: [torchtune/modules/loss/cross_entropy_loss.py · LinearCrossEntropyLoss.compute_cross_entropy / apply_compile_strategy](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/modules/loss/cross_entropy_loss.py)
- 학습에 쓰는 법: 전체 [B,T,V] 로짓 대신 청크(기본 8)만 살아 있게 해 손실 피크를 줄인다
- 함정: 청크 분할까지 컴파일하면 메모리가 오히려 늘어남
- 함정: 마스킹+텐서 병렬 동시 사용 시 컴파일 생략

```
def apply_compile_strategy(self, *args, **kwargs):
    """Applies compile only to the compute_cross_entropy function.
    If compiling CE + chunking operation together, memory requirement is higher."""
logits = self.linear_projection(hidden_chunk)  # [num_valid, vocab_size]
```

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py · linear_cross_entropy_fwd_mainloop_sm90](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py), [verl/workers/kernel/linear_cross_entropy/liger/lce_kernel.py · (Liger 판)](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/workers/kernel/linear_cross_entropy/liger/lce_kernel.py)
- 학습에 쓰는 법: 정책 로그확률을 [T, V] 로짓 없이 계산해 큰 어휘 모델 RL 의 마이크로배치를 키운다
- 함정: 어휘를 CTA 들에 나눠(num_splits) 부분 통계를 다시 합침

```
hidden_shared = T.alloc_shared([effective_num_stages, BLOCK_M, BLOCK_K], dtype)
weight_shared = T.alloc_shared([effective_num_stages, BLOCK_N // 2, BLOCK_K], dtype)
local_max = T.alloc_fragment([BLOCK_M], T.float32)
T.use_swizzle(16)
```

