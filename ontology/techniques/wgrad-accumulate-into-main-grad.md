# 기울기 누적 융합 — wgrad GEMM이 FP32 main_grad 버퍼에 바로 누적(beta=1), 별도 grad 텐서·덧셈 커널 없음 (`wgrad-accumulate-into-main-grad`)

- 분류: `kernel-fusion`
- 병목: `memory-capacity`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/tensor_parallel/layers.py · fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32 / wgrad_gemm_accum_fp16](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py)
- 학습에 쓰는 법: 마이크로배치 누적이 많은 학습에서 BF16 파라미터 + FP32 기울기 누적을 GEMM 에필로그로.
- 함정: grad_added_to_main_grad 플래그로 autograd에 None 반환 — 프레임워크 기본 grad 경로와 섞이면 이중 누적.

```
if weight.main_grad.dtype == torch.float32:
    fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(total_input, grad_output, weight.main_grad)
```

