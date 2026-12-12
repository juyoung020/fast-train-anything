# MoE 그룹 GEMM 용 — 오프셋으로 나뉜 가변 길이 그룹마다 행별 FP8 스케일을 (행 블록 x 그룹) 2D 그리드 Triton 커널 하나로 (`jagged-group-scale-kernel`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `load-imbalance`, `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: MoE 그룹 GEMM 용 — 오프셋으로 나뉜 가변 길이 그룹마다 행별 FP8 스케일을 (행 블록 x 그룹) 2D 그리드 Triton 커널 하나로, 블록·워프는 autotune

## 사례

### [pytorch/ao](../../analyses/pytorch__ao.md)

- 근거: [torchao/prototype/moe_training/kernels/jagged_float8_scales.py · _triton_fp8_per_group_rowwise_scales_kernel](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/prototype/moe_training/kernels/jagged_float8_scales.py)
- 효과: claim: MXFP8 MoE 층 Llama4 Scout ~1.45배, DeepSeekV3 ~1.25배; source: README.md; conditions: MoE 학습 프로토타입 전체 기준
- 학습에 쓰는 법: 개체·그룹마다 길이가 다른 배치(가변 에피소드·MoE)의 통계를 그룹별 커널 반복 없이 한 번에
- 함정: register_fake 로 가짜 구현을 등록해야 torch.compile 추적 가능

```
@triton.autotune(configs=kernel_configs_2D, key=["M", "N_GROUPS"])
# parallelize across rows and groups (offsets)
grid = lambda meta: (triton.cdiv(m, meta["BLOCK_SIZE"]), offsets.numel())
```

