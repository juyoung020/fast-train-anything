# 역전파에서 입력 all-gather/dgrad reduce-scatter를 async로 먼저 띄우고 그 사이 dgrad·wgrad GEMM 실행(CUDA_DEVICE_MAX_CONNECTIONS=1로 발행 순서 보장) (`tp-comm-wgrad-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/tensor_parallel/layers.py · LinearWithGradAccumulationAndAsyncCommunication.backward](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py)
- 학습에 쓰는 법: 모델 병렬 역전파에서 통신을 의존성 없는 GEMM 앞에 발행.
- 함정: 하드웨어 큐가 여러 개면 통신 커널이 GEMM 뒤로 밀려 겹침이 깨진다 — 환경변수 의존.

```
handle = dist_all_gather_func(all_gather_buffer, input, group=tp_group, async_op=True)
# Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
# gather is scheduled before the input gradient computation
total_input = all_gather_buffer
grad_input = grad_output.matmul(weight)
if ctx.sequence_parallel and wgrad_compute: handle.wait()
```

