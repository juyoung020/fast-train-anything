# NVLink P2P IPC 버퍼로 작은 메시지는 1단(one-shot), 큰 메시지는 2단(reduce-scatter+all-gather) all-reduce (`custom-allreduce-p2p`)

- 분류: `multi-device`
- 병목: `communication`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/custom_all_reduce.cuh · cross_device_reduce_1stage, cross_device_reduce_2stage, CustomAllreduce::allreduce](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/custom_all_reduce.cuh)
- 학습에 쓰는 법: 텐서 병렬 추론·학습에서 수십~수백 KB 활성 all-reduce 는 NCCL 대신 P2P 단일 커널이 지연이 짧다
- 함정: CUDA Graph 안에서는 피어 포인터를 캡처 시점에 모르므로 rank data 슬롯을 늘려 두고 캡처 뒤 IPC 핸들을 교환해 채운다
- 함정: 2단계에서 같은 tid 가 같은 원소를 모아야 장치 간 가시성이 보장된다

```
if (world_size_ == 2) { KL(ngpus, cross_device_reduce_1stage); }
else if ((world_size_ <= 4 && bytes < 512 * 1024) ||
         (world_size_ <= 8 && bytes < 256 * 1024)) { ...1stage }
```

