# unslothai/unsloth — 단일 GPU LLM 파인튜닝 가속

## 개요
LoRA/QLoRA 파인튜닝의 순·역전파를 PyTorch 자동 미분 그래프 대신 **손으로 유도한 autograd.Function + Triton 커널**로 바꾼 라이브러리. 학습 핵심은 `unsloth/kernels/` (교차 엔트로피, RMSNorm, RoPE, SwiGLU/GEGLU, fast_lora, MoE grouped GEMM, NF4/FP8/NVFP4 역양자화). 지금은 로컬 UI(Studio)·추론까지 커져 저장소가 매우 큼.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| 2배 빠르고 VRAM 70% 덜 씀 | README.md | 기준·하드웨어 미명시(마케팅 수치) |
| 8192 청크·4 워프가 65536 청크·32 워프보다 1.5–1.9배 | kernels/cross_entropy_loss.py 주석 | B200, bf16, vocab 128K–262K |
| 같은 8192/4 설정이 sm120 에서 1.09–1.41배 | 같은 파일 | RTX PRO 6000 |

## 기법
### 1. LoRA 블록 융합 autograd (fused-lora-autograd)
- 병목: PEFT 기본 경로는 base matmul, A matmul, B matmul, 더하기를 따로 하고 각각 활성을 저장.
- 구현: `LoRA_MLP`/`LoRA_QKV`/`LoRA_W` 가 SwiGLU MLP 전체의 기울기를 직접 계산. docstring 에 dC/dAg = X.T @ (D @ W.T * df * g) @ B.T 식이 그대로 있음. `matmul_lora` 는 X@A 를 Q/K/V 가 공유(`_shared_XA`), 기울기는 `addmm_` 로 제자리 누적, NF4 base 의 dX 는 `nf4_addmm_` 로 역양자화 캐시에서 바로.
- 함정: dropout·lora_bias·DTensor·forward-mode AD 면 융합을 끔. gfx12 bf16 은 K 가 64 배수 아니면 범위 밖 읽기(꼬리 분리 `_tokens_addmm_`).
- 학습에 쓰는 법: 작은 정책망이라도 "층 묶음 하나 = 손 유도 backward 하나"로 만들면 중간 텐서 저장과 커널 수가 줄어든다.

### 2. 역양자화 전역 버퍼 (dequant-scratch-buffer-reuse)
`fast_dequantize(use_global_buffer=True)` 는 장치별 `WEIGHT_BUFFERS` 하나를 최대 크기로 `resize_` 해 두고 `view(shape)` 로 층마다 덮어쓴다. 할당자 왕복이 없고 피크 메모리가 층 하나 분량. 이중 양자화(absmax 를 다시 8비트) 는 `cdequantize_blockwise_fp32` 로 absmax 를 먼저 풀고 `+offset`.

### 3. 어휘 청크 교차 엔트로피 (chunked-vocab-logsumexp)
```
256K vocab divided in 4 chunks  |-65536-| x4
logsumexp(chunked_logsumexp) - x
```
- 행 하나를 (행, 청크) 격자로 쪼개 각 프로그램이 청크 logsumexp 를 쓰고 다시 축약. 레지스터 압박이 줄어 B200 에서 1.5–1.9배.
- 수치: 레이블 기울기 exp(x-lse)-1 은 확신 레이블에서 0 이 됨 → `_expm1_neg(loss)` (Kahan 트릭, libdevice 없이 tl.exp/tl.log 만). 손실은 softplus(lse_others - x) 로 정확하게.
- 레이블 범위 검사는 `torch._assert_async` — 호스트 동기화 없음.

### 4. 세대별 실측 타일표 (per-arch-measured-tile-table)
`_CHUNKED_FORWARD_CONFIGS = {(7,5):(16384,8), (8,0):(16384,8,≤163840), (10,0):(8192,4), (12,0):(8192,4)}`, 그리고 `evict_first` 캐시 힌트는 T4·L4·A100 에만(H100·B200 에선 손해). 런타임 autotune 없이 결정적.

### 5. RMSNorm rstd 만 저장 (save-rstd-recompute-norm)
forward 는 행당 `inv_var` 스칼라만 `tl.store(r, inv_var)`, backward 에서 정규화 값 재계산. dW 는 프로그램별 fp32 부분합(fla-org 방식)으로 원자 연산 없음. AMD/NVIDIA 에서 여러 행 커널이 한 행 커널의 축약 순서를 비트 단위로 재현하도록 WARPS 를 맞춤.

### 6. MoE grouped GEMM (fused-moe-grouped-gemm-permute)
전문가 루프 → grouped GEMM 한 커널. 토큰→전문가 순 gather 를 첫 GEMM 프롤로그(PERMUTE_X), 역순 scatter 를 둘째 GEMM 에필로그(PERMUTE_Y), top-k 가중치 곱을 에필로그(추론만)에 융합. W 는 `tl.make_tensor_descriptor` TMA 로드. 순·역 6개 GEMM 각각 설정 필요 → autotune.

### 7. 체크포인트 활성 CPU 오프로드 (activation-checkpoint-cpu-offload)
`Unsloth_Offloaded_Gradient_Checkpointer` — 구현은 unsloth_zoo 저장소, 여기선 import·패치만.

## 검증·측정
- MoE: 참조 구현과 순·역전파 대조 테스트, `benchmark_fused_moe.py --autotune` 로 H100 측정.
- RMSNorm: 축약 순서 비트 재현.

## 반면교사
- 큰 BLOCK·많은 워프 = 빠르다는 가정이 B200 에서 틀림(레지스터).
- 2배·70% 주장은 재현 스크립트·기준 명시 없음.

## 출처
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/fast_lora.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/utils.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/rms_layernorm.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/moe/grouped_gemm/kernels/forward.py
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/moe/README.md
- https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/models/_utils.py
