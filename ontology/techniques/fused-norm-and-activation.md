# 융합 LayerNorm(contrib 은 행 크기별 커널 특성 템플릿 + 반-CUDA 역전파) (`fused-norm-and-activation`)

- 분류: `kernel-fusion`
- 병목: `activation-memory`, `memory-bandwidth`
- 사용 저장소: 3개

다른 이름: RMSNorm/LayerNorm/SwiGLU/GeGLU/RoPE 를 행 단위 Triton 커널로 융합, rstd 만 저장해 역전파 재계산 / Triton RMSNorm·RoPE(패딩)·SwiGLU 융합 / 융합 LayerNorm(contrib 은 행 크기별 커널 특성 템플릿 + 반-CUDA 역전파)

## 사례

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- 근거: [apex/contrib/csrc/layer_norm/ln_fwd_kernels.cuh · ln_fwd_kernel](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/contrib/csrc/layer_norm/ln_fwd_kernels.cuh), [apex/contrib/csrc/layer_norm/ln_kernel_traits.h · Kernel_traits](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/contrib/csrc/layer_norm/ln_kernel_traits.h)
- 학습에 쓰는 법: 고정 은닉 크기별로 특수화된 정규화 커널

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- 근거: [xformers/ops/_triton/rmsnorm_kernels.py · rmsnorm 커널](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/rmsnorm_kernels.py), [xformers/ops/_triton/rope_padded_kernels.py · rope_padded](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/rope_padded_kernels.py)
- 학습에 쓰는 법: 정규화·위치 인코딩 융합

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- 근거: [src/liger_kernel/ops/rms_norm.py · _rms_norm_forward_kernel (casting_mode, RSTD_ptr)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rms_norm.py), [src/liger_kernel/ops/swiglu.py · swiglu 커널(Blackwell 열 타일링)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/swiglu.py), [src/liger_kernel/ops/fused_add_rms_norm.py · 잔차 덧셈 + RMSNorm 융합](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/fused_add_rms_norm.py)
- 학습에 쓰는 법: 정규화·활성화·잔차를 합쳐 HBM 왕복을 줄이고 통계만 저장
- 함정: 모델마다 FP32 캐스팅 위치가 달라(Llama 는 rstd 만 FP32, Gemma 는 전부) 정확도 대조 필수
- 함정: H100 튜닝(행 하나=블록)이 Blackwell 넓은 행에서 occupancy 부족 → 1024 열 타일 2D 그리드(swiglu.py 주석)

```
rstd = rsqrt(mean_square + eps)
tl.store(rstd_base, rstd)          # 역전파용 통계 1개만 저장
casting_mode: tl.constexpr         # Llama/Gemma 캐스팅 규칙을 컴파일 상수로
```

