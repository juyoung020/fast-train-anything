# 역전파에서 입력 all-gather/dgrad reduce-scatter를 async로 먼저 띄우고 그 사이 dgrad·wgrad GEMM 실행(CUDA_DEVICE_MAX_CONNECTIONS=1로 발행 순서 보장) (`tp-comm-wgrad-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 3개

다른 이름: TE userbuffer 기반 TP 통신 파이프라인 겹침 — 통신 SM 16개 기본, GEMM-ReduceScatter 4분할, CUDA_DEVICE_MAX_CONNECTIONS=1 필수 / TP column_linear 정방향에서 all-gather를 async로 띄우고 그동안 이미 가진 자기 샤드 입력×자기 가중치 부분을 먼저 matmul / 역전파에서 입력 all-gather/dgrad reduce-scatter를 async로 먼저 띄우고 그 사이 dgrad·wgrad GEMM 실행(CUDA_DEVICE_MAX_CONNECTIONS=1로 발행 순서 보장)

## 사례

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- 근거: [docs/performance-guide.md · CommOverlapConfig.tp_comm_overlap / num_splits](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md), [src/megatron/bridge/training/comm_overlap.py · CommOverlapConfig](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/src/megatron/bridge/training/comm_overlap.py)
- 학습에 쓰는 법: 통신 SM 수·분할 수를 프로파일로 조정하는 노브.
- 함정: 분할이 작으면 노출 통신 증가, 크면 GEMM 웨이브 양자화로 손해 — 4가 대개 최적(문서).
- 함정: userbuffer는 초기화 시 정적 등록 — 스텝마다 활성 shape가 바뀌면 불가.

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

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- 근거: [src/nanotron/parallel/tensor_parallel/functional.py · _ColumnLinearAsyncCommunication.forward (same_device_shard)](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/parallel/tensor_parallel/functional.py)
- 학습에 쓰는 법: 통신을 기다리는 동안 이미 도착한 데이터로 할 수 있는 계산을 먼저(GPU 유휴 제거).
- 함정: 역방향도 all-gather/reduce-scatter 핸들 2개를 wgrad 계산 뒤에 wait 하도록 순서를 짜야 한다.

```
handle = dist.all_gather_into_tensor(gathered_tensor, tensor, group=group, async_op=True)
# Compute a shard of column_linear in the same time of AllGather
# We could compute the matmul of current holding shard and the current rank's weight
```

