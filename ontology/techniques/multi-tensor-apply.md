# 여러 텐서 주소·크기를 커널 인자 구조체에 담아(깊이별 최대 110/64/48/36/30개) 하나의 런치로 옵티마이저를 모든 텐서에 적용 (`multi-tensor-apply`)

- 분류: `launch-sync`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- 근거: [csrc/adam/multi_tensor_apply.cuh · TensorListMetadata / depth_to_max_tensors / multi_tensor_apply_kernel](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/multi_tensor_apply.cuh)
- 학습에 쓰는 법: 파라미터 텐서가 수백 개인 모델의 옵티마이저는 텐서별 커널 대신 multi-tensor 런치.
- 함정: 커널 인자 4KB 한도 때문에 텐서 수가 깊이별로 제한 — 넘으면 여러 런치.

```
constexpr int depth_to_max_tensors[5] = {110, 64, 48, 36, 30};
constexpr int depth_to_max_blocks[5] = {320, 320, 320, 320, 320};
... unsigned char block_to_tensor[depth_to_max_blocks[n - 1]];
```

