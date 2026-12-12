# GPTQ 블록 안 열 루프를 CUDA 커널 하나로 (`fused-gptq-block-kernel`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`, `python-overhead`
- 사용 저장소: 1개

다른 이름: GPTQ 블록 안 열 루프를 CUDA 커널 하나로 — CTA 1개 = 출력 행 1개, 레인 1개 = 열 1개를 레지스터에 두고 피벗 레인이 공유메모리로 오차를 알린 뒤 남은 열이 갱신

## 사례

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- 근거: [gptqmodel_ext/gptq_block/gptq_block.cu · block_update_kernel](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel_ext/gptq_block/gptq_block.cu)
- 학습에 쓰는 법: 열마다 작은 텐서 연산을 수백 번 발사하는 순차 갱신 루프는 행 병렬 + 열 직렬 커널 하나로
- 함정: eager 와 비트 동일하려고 __fdiv_rn/__fmul_rn/__fsub_rn 로 반올림 고정, 호스트는 --fmad=false, NaN 은 torch.clamp 처럼 보존
- 함정: 블록 폭(kWidth)이 스레드 수 — 블록당 __syncthreads 2회 x 열 수

```
// One CTA owns one output row. Each lane keeps one column in a register;
// the pivot lane publishes the error before the remaining columns update.
if (col == pivot) { ... pivot_error = __fdiv_rn(residual, diagonal); }
__syncthreads();
if (col >= pivot) value = __fsub_rn(value, __fmul_rn(pivot_error, h));
__syncthreads();
```

