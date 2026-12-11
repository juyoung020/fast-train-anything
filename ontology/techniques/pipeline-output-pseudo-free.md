# 다음 단계로 보낸 출력 텐서의 .data를 1원소로 바꿔 메모리 해제하고, C++ autograd 엔진을 직접 호출해 shape 검사 우회 (`pipeline-output-pseudo-free`)

- 분류: `memory-saving`
- 병목: `activation-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/pipeline_parallel/schedules.py · deallocate_output_tensor / custom_backward](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/pipeline_parallel/schedules.py)
- 학습에 쓰는 법: grad_fn만 필요한 출력은 데이터를 버려 파이프라인 in-flight 활성 메모리 절감.
- 함정: 뷰 텐서는 해제 효과 없음(단언).

```
assert out._base is None, "counter-productive to free a view of another tensor."
out.data = torch.empty((1,), device=out.device, dtype=out.dtype)
...
Variable._execution_engine.run_backward(tensors=(output,), grad_tensors=(grad_output,), ...)
```

