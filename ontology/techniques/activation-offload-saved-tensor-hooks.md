# 활성 오프로드 — 통신 전용 스트림 + 고정 메모리 + 최근 N 개 GPU 보관(stash) (`activation-offload-saved-tensor-hooks`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `gpu-idle`, `pcie-transfer`
- 사용 저장소: 2개

다른 이름: saved_tensors_hooks 로 활성을 CPU 로 내리고 별도 스트림으로 전송 겹치기 / 활성 오프로드 — 통신 전용 스트림 + 고정 메모리 + 최근 N 개 GPU 보관(stash)

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · Activation offloading](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- 학습에 쓰는 법: 긴 문맥에서 체크포인트로도 모자랄 때 활성 피크를 CPU RAM 으로 넘긴다
- 함정: 출력 텐서처럼 곧 다시 쓰는 텐서는 오프로드하지 않음(크기·문맥 기준 선별)

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- 근거: [torchtune/training/_activation_offloading.py · OffloadActivations](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/training/_activation_offloading.py)
- 학습에 쓰는 법: 체크포인트와 함께 써서 긴 문맥에서도 큰 마이크로배치를 유지하면서 전송은 계산 뒤로 숨긴다
- 함정: min_offload_size(기본 1024 바이트) 미만 텐서는 오프로드 안 함
- 함정: max_fwd_stash_size(기본 5)를 키우면 겹침이 좋아지나 메모리 증가
- 함정: 역전파에서 뷰가 살아 있으면 record_stream 으로 해제를 미뤄야 함(Track views 노트)
- 함정: 고정 메모리 사용 전 가상 메모리 충분한지 검사

```
self.s1 = torch.Stream()  # comms stream
# Sync in, offload, and add an event to sync back later
self.s1.wait_stream(self.s0)
cpu_tensor.copy_(activation, non_blocking=True)
event = self.s1.record_event()
self.fwd_stash[tensor_id] = (activation, event)
```

