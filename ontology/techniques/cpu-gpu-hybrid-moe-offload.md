# MoE 에서 자주 쓰는 전문가·어텐션은 GPU, 드문 전문가는 CPU 메모리·CPU 계산으로 — 가중치를 PCIe 로 옮기지 않고 활성만 오감 (`cpu-gpu-hybrid-moe-offload`)

- 분류: `multi-device`
- 병목: `gpu-idle`, `memory-capacity`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- 근거: [kt-kernel/operators/amx/moe_base.hpp · AMX_MOE_BASE](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/operators/amx/moe_base.hpp), [README.md · Heterogeneous expert placement (hot experts on GPU, cold experts on CPU)](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/README.md)
- 효과: claim: MoE SFT 에서 ZeRO-Offload 대비 6-12배; source: README.md; conditions: 저장소 벤치 MoE SFT 작업
- 학습에 쓰는 법: VRAM 보다 큰 MoE 정책을 RL·SFT 할 때 가중치 대신 활성만 CPU↔GPU 로 보내고 CPU 계산을 GPU 계산과 겹친다
- 함정: CPU 전문가 계산이 GPU 계산보다 길면 GPU 가 논다 — 핫/콜드 배치를 라우팅 통계로 정해야 한다

