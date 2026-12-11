# 같은 입력을 읽는 q/k/v·gate/up 투영을 출력 축으로 이어 붙인 넓은 Linear 하나로 (`fused-parallel-projection`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [google-ai-edge/litert-torch](../../analyses/google-ai-edge__litert-torch.md)

- 근거: [litert_torch/generative/export_hf/core/fused_linear.py · FusibleLinear / FusionNotSupportedError](https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/fused_linear.py)
- 학습에 쓰는 법: 정책·가치 헤드처럼 같은 특징을 읽는 여러 Linear를 하나의 GEMM으로 합친다
- 함정: 사전 양자화 층은 fuse_linear_modules 를 직접 구현해야 하고 아니면 예외 + 끄는 플래그 안내

```
Model patches fuse projections that read the same input into one wider
projection along the output dimension.
FUSE_QKV_FLAGS = "--fuse_qkv=False --use_qkv_norm_rope_composite=False"
```

