# FP32 마스터·Adam 상태를 핀 CPU 메모리(또는 NVMe)에 두고 CPU Adam으로 갱신, BF16 사본만 GPU로 복사 (`cpu-offload-optimizer`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `optimizer-state-memory`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- 근거: [deepspeed/runtime/zero/stage_1_and_2.py · cpu_offload / cpu_offload_pin_memory](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage_1_and_2.py), [csrc/includes/cpu_adam.h · set_params_copy (bf16 사본 동시 기록)](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/cpu_adam.h)
- 학습에 쓰는 법: GPU 메모리 1장에 큰 모델을 학습해야 할 때 마지막 수단.
- 함정: PCIe 대역폭이 상한 — 배치·누적 스텝을 키워 갱신 빈도를 낮춰야 이득.

