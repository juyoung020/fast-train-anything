# SVDQuant — 이상치를 16비트 저랭크 가지 L1·L2 로 흡수하고 잔차만 4비트 (`low-rank-outlier-branch-fused`)

- 분류: `kernel-fusion`
- 병목: `memory-roundtrip`, `numerical-drift`
- 사용 저장소: 1개

다른 이름: SVDQuant — 이상치를 16비트 저랭크 가지 L1·L2 로 흡수하고 잔차만 4비트, 저랭크 down 은 활성 양자화 커널에, up 은 4비트 GEMM 에필로그에 융합해 추가 메모리 왕복 제거

## 사례

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- 근거: [src/kernels/zgemm/gemm_w4a4.cuh · quantize_w4a4_fuse_lora_kernel](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh), [src/kernels/zgemm/lora.cuh · Lora::EpilogueLoraDown](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/lora.cuh)
- 효과: claim: 저랭크 가지 오버헤드 57% → 융합으로 제거; source: README.md; conditions: rank 32
- 학습에 쓰는 법: 주 경로 + 작은 보조 경로(LoRA 어댑터·잔차 보정)가 같은 입력/출력을 공유하면 커널을 합쳐 추가 읽기·쓰기를 없앤다(QLoRA 학습에도 해당)
- 함정: 같은 입력을 쓰는 두 커널(down 투영·양자화), 같은 출력을 쓰는 두 커널(up 투영·4비트 GEMM)끼리 묶는 것이 원칙
- 함정: GLU 를 융합하면 N 이 절반(fuse_glu) — 인덱스 규약 주의

```
template<bool fuse_glu, bool use_fp4>
struct quantize_w4a4_fuse_lora_kernel {
    ... Base::template load_act_to_fpsum<fuse_glu>()(args.input + m_offset * args.actualN + n_offset, ...
    EpilogueLoraDown()(binfo, ..., {.lora_wgt_down = args.lora_wgt_down, .lora_act = args.lora_act, .rank = args.lora_rank});
    EpilogueQuantize<false, false, use_fp4>()(..., {.qout = args.output, ..., .smooth_factor = args.smooth_factor});
```

