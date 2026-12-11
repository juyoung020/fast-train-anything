# 활성 체크포인트 모드 sel/full/offload 와 적용 층 수(MP_AC_LAYERS) 선택 (`activation-checkpoint-cpu-offload`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-capacity`
- 사용 저장소: 3개

다른 이름: 그래디언트 체크포인트 경계 활성을 CPU 로 비동기 내리고 역전파 때 올리기 / 체크포인트 층 입력을 non_blocking 으로 CPU 에 저장, 역전파 때 올려 재계산(unsloth 식) / 활성 체크포인트 모드 sel/full/offload 와 적용 층 수(MP_AC_LAYERS) 선택

## 사례

### [alibaba/Pai-Megatron-Patch](../../analyses/alibaba__Pai-Megatron-Patch.md)

- 근거: [examples/qwen3/README.md · AC=${19} # 激活检查点模式: sel, full, offload, false](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/qwen3/README.md)
- 학습에 쓰는 법: 선택적 재계산을 기본으로, 부족하면 일부 층만 full 또는 CPU offload.

### [hiyouga/LlamaFactory](../../analyses/hiyouga__LlamaFactory.md)

- 근거: [src/llamafactory/model/model_utils/checkpointing.py · get_unsloth_gradient_checkpointing_func (UnslothGradientCheckpointing)](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/checkpointing.py)
- 학습에 쓰는 법: 층 입력만 CPU 에 두어 체크포인트 메모리를 층 수와 무관하게
- 함정: 별도 스트림·고정 메모리 없이 non_blocking 만 써서 실제 겹침은 제한적(추정)

```
saved_hidden_states = hidden_states.to("cpu", non_blocking=True)
with torch.no_grad():
    outputs = forward_function(hidden_states, *args)
...
hidden_states = hidden_states.to("cuda", non_blocking=True).detach()
```

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/models/_utils.py · Unsloth_Offloaded_Gradient_Checkpointer (unsloth_zoo.gradient_checkpointing 에서 import)](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/models/_utils.py)
- 학습에 쓰는 법: 긴 문맥 LoRA 에서 층 입력만 CPU 에 보관해 GPU 활성 메모리를 층 수와 무관하게 만든다
- 함정: 실제 구현은 별도 저장소 unsloth_zoo 에 있음(이 저장소는 재수출만)

