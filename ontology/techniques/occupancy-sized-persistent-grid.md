# 사전 컴파일로 레지스터·공유메모리 사용량을 읽어 occupancy 를 계산하고 그리드를 SM×occupancy 로 고정 (`occupancy-sized-persistent-grid`)

- 분류: `registers-occupancy`
- 병목: `launch-overhead`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/02-fused-softmax.py · softmax (kernel.warmup, n_regs, occupancy, num_programs)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/02-fused-softmax.py)
- 학습에 쓰는 법: 행 단위 커널(정규화·softmax·보상 계산)을 SM 수에 맞춘 지속 그리드로 돌려 launch·꼬리 비용 감소
- 함정: 장치별 레지스터 수(NUM_REGS)·공유메모리 한도를 런타임에 읽어야 이식 가능

```
kernel = softmax_kernel.warmup(..., num_stages=num_stages, num_warps=num_warps, grid=(1, ))
n_regs = kernel.n_regs
occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)
occupancy = min(occupancy, SIZE_SMEM // size_smem)
num_programs = NUM_SM * occupancy
for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages): ...
```

