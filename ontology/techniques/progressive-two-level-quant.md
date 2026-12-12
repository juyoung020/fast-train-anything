# 2단계 양자화 — 가중치를 먼저 채널별 FP 스케일로 INT8, 다시 그룹별 INT8 스케일·영점으로 UINT4 (`progressive-two-level-quant`)

- 분류: `quantization`
- 병목: `compute-bound`, `instruction-throughput`
- 사용 저장소: 1개

다른 이름: 2단계 양자화 — 가중치를 먼저 채널별 FP 스케일로 INT8, 다시 그룹별 INT8 스케일·영점으로 UINT4 — 실행 시 4비트→INT8 복원만 하고 INT8 텐서코어로 GEMM, 부동소수 스케일은 에필로그에서 1회

## 사례

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- 근거: [kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu · share_to_reg_one_stage_B / mma_m16n8k32](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)
- 효과: claim: TensorRT-LLM 대비 처리량 1.2~3.5배; source: README.md; conditions: A100·L40S
- 학습에 쓰는 법: 저비트 가중치를 정수 텐서코어에 바로 먹이려면 복원 결과가 INT8 범위에 머물도록 양자화를 설계
- 함정: 2단계 그룹 스케일이 INT8 범위를 넘지 않도록 1단계 범위를 보수적으로 잡아야 함(추정: 오버플로 방지)
- 함정: README: A100 은 채널별, L40S 는 그룹별 판이 권장 — GPU 별로 최적 판이 다름

```
"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
dense_kernel0(..., in_feats, kernel, zeros, scales_i8, wscales, ascales, out_feats, ...)
```

