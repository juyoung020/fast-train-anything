# 하드웨어 MMA 가 FP4 를 못 받으면 가중치만 4비트로 DRAM 에 두고 B 조각을 소비 직전 레지스터 (`weight-only-dequant-on-load`)

- 분류: `quantization`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: 하드웨어 MMA 가 FP4 를 못 받으면 가중치만 4비트로 DRAM 에 두고 B 조각을 소비 직전 레지스터(또는 K-strip 단위 공유메모리)에서 bf16 으로 풀어 기존 밀집 MMA 에 공급 — 처리량이 아니라 상주(메모리) 이득

## 사례

### [modular/modular](../../analyses/modular__modular.md)

- 근거: [max/kernels/src/linalg/matmul/gpu/apple/FP4_DESIGN.md · Approach - weight-only quantization / Correctness anchor](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/apple/FP4_DESIGN.md), [max/kernels/src/linalg/matmul/gpu/apple/fp4_matmul.mojo · fp4 matmul kernel](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/apple/fp4_matmul.mojo)
- 학습에 쓰는 법: 메모리가 빠듯한 장치에서 큰 정책·월드 모델을 올릴 때 가중치만 저비트로, 정답은 '풀어서 밀집 GEMM'과 비트 대조
- 함정: 역양자화 조각을 밀집 경로와 같은 레인→원소 순서로 내야 비트 동일 — 새 레이아웃을 만들면 검증 부담
- 함정: 텐서 단위 스케일은 커널 밖 matmul 후 곱셈(float32)으로 접음

```
The FP4 weight is dequantized to bfloat16 at the point it is consumed for the MMA — either in-register per
B-fragment ... or cooperatively into threadgroup memory once per K-strip
It is not a throughput win: dequant-on-load is slower per FLOP than a dense bf16 GEMM
the fused dequant-matmul is **bit-for-bit identical** to "materialize the weight to bfloat16, then run the dense GEMM."
```

