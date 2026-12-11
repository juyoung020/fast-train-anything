# 큰 K 블록(64x576)을 TMA 9개(64x64)로 쪼개 각 조각 도착 즉시 GEMM 시작 (`fine-grained-tma-gemm-pipelining`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- 근거: [docs/20250422-new-kernel-deep-dive.md · Fine-grained TMA copy - GEMM pipelining](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- 학습에 쓰는 법: 큰 타일 로드 하나를 기다리지 말고 조각 단위 배리어로 첫 GEMM 을 일찍 시작해 GPU 유휴 감소

