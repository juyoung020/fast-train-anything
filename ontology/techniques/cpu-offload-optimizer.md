# 역전파 hook 에서 파라미터별 기울기를 측면 스트림으로 핀 메모리에 non_blocking D2H 복사 + 이벤트 기록 (`cpu-offload-optimizer`)

- 분류: `memory-saving`
- 병목: `gpu-idle`, `memory-capacity`, `optimizer-state-memory`, `pcie-transfer`
- 사용 저장소: 4개

다른 이름: FP32 마스터·Adam 상태를 핀 CPU 메모리(또는 NVMe)에 두고 CPU Adam으로 갱신, BF16 사본만 GPU로 복사 / 역전파 hook 에서 파라미터별 기울기를 측면 스트림으로 핀 메모리에 non_blocking D2H 복사 + 이벤트 기록, step 은 준비된 순서대로 CPU 에서 갱신 후 H2D / 옵티마이저 상태를 0~1 비율만큼만 CPU 로 offload(HybridDeviceOptimizer) / 옵티마이저 상태와 스텝을 CPU 로(기울기도 선택적으로)

## 사례

### [alibaba/Pai-Megatron-Patch](../../analyses/alibaba__Pai-Megatron-Patch.md)

- 근거: [examples/deepseek_v3/README.md · OPTIMIZER_OFFLOAD=${20} # false, 或输入0～1的小数作为参数offload比例](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/deepseek_v3/README.md), [megatron_patch/fixes/optimizer_offloading/README.md · DistributedOptimizer._copy_model_params_to_main_params 수정](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/megatron_patch/fixes/optimizer_offloading/README.md)
- 학습에 쓰는 법: GPU 메모리가 조금 모자랄 때 전부 offload 하지 말고 필요한 비율만 내려 CPU 단계 시간을 최소화.
- 함정: Megatron-LM-250328 의 offload 경로는 패치 없이 쓰면 수렴하지 않음(README 경고: '请务必执行如下链接的修复，否则会出现不收敛')

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- 근거: [deepspeed/runtime/zero/stage_1_and_2.py · cpu_offload / cpu_offload_pin_memory](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/deepspeed/runtime/zero/stage_1_and_2.py), [csrc/includes/cpu_adam.h · set_params_copy (bf16 사본 동시 기록)](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/cpu_adam.h)
- 학습에 쓰는 법: GPU 메모리 1장에 큰 모델을 학습해야 할 때 마지막 수단.
- 함정: PCIe 대역폭이 상한 — 배치·누적 스텝을 키워 갱신 빈도를 낮춰야 이득.

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- 근거: [docs/source/tutorials/memory_optimizations.rst · Offloading Optimizer/Gradient states to CPU (torchao CPUOffloadOptimizer)](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/docs/source/tutorials/memory_optimizations.rst)
- 학습에 쓰는 법: 단일 GPU 전체 파인튜닝에서 옵티마이저 상태를 RAM 으로 넘긴다
- 함정: CPU 옵티마이저 스텝이 병목 → 전체 bf16, 큰 배치·누적으로 스텝당 GPU 작업을 늘려 상각
- 함정: 페이지드 8비트는 메모리 절감이 크고 torchao AdamW8bit 는 속도가 빠름(문서 비교)

### [pytorch/ao](../../analyses/pytorch__ao.md)

- 근거: [torchao/optim/cpu_offload.py · CPUOffloadOptimizer](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/cpu_offload.py)
- 효과: claim: ViT giant 1.1B 메모리 9.82GB → 5.24GB, 스텝 1.27s → 1.52s (DeepSpeed ZeRO-Offload 3.13s); source: torchao/optim/README.md; conditions: 4070Ti SUPER 16GB
- 학습에 쓰는 법: 소비자 GPU(16GB)에서 큰 모델 학습 시, 역전파와 D2H 복사를 겹쳐 GPU 유휴 없이 옵티마이저를 CPU 로
- 함정: CPU RAM 은 모델 2배 + 옵티마이저 상태만큼 더 필요
- 함정: 같은 파라미터의 기울기가 두 번 오면 큐 끝으로 다시 넣어 순서 유지

```
self.stream.wait_stream(getattr(torch, self.device).current_stream())
p_host.grad.copy_(p_device.grad, non_blocking=True)
self.queue[p_device] = self.stream.record_event()
p_host = torch.empty_like(p_device, device="cpu", pin_memory=True)
```

