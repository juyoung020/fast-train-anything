# 계산은 BF16, 역전파용 저장 활성만 FP8-E4M3(1x128 타일, FP32 스케일)로 + 나머지 활성 CPU offload(복사 엔진) (`fp8-activation-storage-only`)

- 분류: `memory-saving`
- 병목: `activation-memory`
- 사용 저장소: 1개

## 사례

### [ref/moonshot](../../analyses/ref__moonshot.md)

- 근거: [https://arxiv.org/abs/2507.20534 · Activation reduction](https://github.com/ref/moonshot/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2507.20534)
- 효과: claim: GPU당 상태 약 30GB, 모델병렬 256 GPU 로 1T 학습; source: https://arxiv.org/abs/2507.20534; conditions: H800, PP16(VPP)·EP16·ZeRO-1
- 학습에 쓰는 법: 재계산(LayerNorm·SwiGLU·MLA up-proj) + FP8 저장 + offload 조합으로 PP 단을 줄인다.
- 함정: FP8 은 저장에만 — 계산엔 쓰지 않아 정확도 위험을 줄임

