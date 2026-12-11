# 파라미터·기울기를 연속 버퍼로 두고 버킷 단위로 기울기가 준비되는 즉시 async reduce-scatter/all-reduce 발행(_coalescing_manager) (`bucketed-grad-reduce-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`, `latency-bound`, `launch-overhead`
- 사용 저장소: 4개

다른 이름: AccumulateGrad 노드에 훅을 걸어 25MB 버킷이 다 차면 async all-reduce, 역전파 끝 콜백에서 wait; 누적 중엔 no_sync / 기울기가 준비되는 대로 파라미터별 비동기 all-reduce를 걸어 역전파와 통신 겹치기 / 작은 그래디언트 텐서를 임계 바이트까지 퓨전 버퍼에 이어 붙여 집합 통신 한 번으로 / 파라미터·기울기를 연속 버퍼로 두고 버킷 단위로 기울기가 준비되는 즉시 async reduce-scatter/all-reduce 발행(_coalescing_manager)

## 사례

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- 근거: [megatron/core/distributed/param_and_grad_buffer.py · _ParamAndGradBucketGroup.start_grad_sync / finish_grad_sync / register_grad_ready](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/distributed/param_and_grad_buffer.py)
- 학습에 쓰는 법: 데이터 병렬 역전파와 기울기 통신을 겹치는 표준 패턴. 버킷 크기가 지연·대역폭 균형점.
- 함정: 첫 배치·기울기 누적 중엔 no-op 처리 필요(start_grad_sync 주석).

### [horovod/horovod](../../analyses/horovod__horovod.md)

- 근거: [horovod/common/controller.cc · Controller::FuseResponses](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/controller.cc), [horovod/common/fusion_buffer_manager.cc · FusionBufferManager](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/fusion_buffer_manager.cc)
- 학습에 쓰는 법: RL 정책·가치망의 작은 파라미터 그래디언트를 하나의 평탄 버퍼로 합쳐 all-reduce 한 번
- 함정: 배치 D2D memcpy 를 쓰면 텐서마다 16B 패딩(BATCHED_D2D_PADDING) 정렬
- 함정: dtype·장치·스케일·감산 연산이 다르면 합칠 수 없음 — 혼합 정밀도 모델은 버킷이 쪼개짐

```
if (response.response_type() == new_response.response_type() &&
    response.devices() == new_response.devices() &&
    response.tensor_type() == new_response.tensor_type() &&
    tensor_size + new_tensor_size <= TensorFusionThresholdBytes() &&
    response.prescale_factor() == new_response.prescale_factor() && ...) {
  // These tensors will fuse together well.
  tensor_size += new_tensor_size;
```

### [huggingface/picotron](../../analyses/huggingface__picotron.md)

- 근거: [picotron/data_parallel/data_parallel.py · DataParallelBucket (bucket_cap_mb=25, grad_acc_fn.register_hook, require_backward_grad_sync)](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/data_parallel.py), [picotron/data_parallel/bucket.py · BucketManager](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/bucket.py)
- 학습에 쓰는 법: DDP를 직접 짤 때 최소 구현 참조.
- 함정: 기울기 누적 스텝에선 require_backward_grad_sync=False 로 통신 생략해야 한다.

```
grad_acc_fn = param_tmp.grad_fn.next_functions[0][0]
grad_acc_fn.register_hook(self._make_param_hook(param, self.bucket_manager))
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- 근거: [tests/adapters.py · get_ddp: overlaps communication with backprop computation by asynchronously communicating gradients as they are ready](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py), [tests/adapters.py · ddp_on_after_backward (finish_gradient_synchronization)](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py)
- 학습에 쓰는 법: 다중 GPU 학습에서 마지막 층 기울기부터 통신 시작
- 함정: 옵티마이저 step 전에 모든 비동기 핸들 wait 필요(on_after_backward 훅)
- 함정: 파라미터별 통신은 작은 텐서가 많으면 지연 한계 — 버킷으로 묶는 게 다음 단계(PyTorch DDP 기본)

```
This container should overlaps communication with backprop computation
by asynchronously communicating gradients as they are ready
in the backward pass. The gradient for each parameter tensor
is individually communicated.
```

