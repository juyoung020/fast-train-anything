# 학습→롤아웃 가중치 동기화를 고정 크기 버킷 2개(송·수신 겹치기)로 스트리밍 브로드캐스트 (`bucketed-weight-broadcast-pipeline`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`, `memory-capacity`, `pcie-transfer`
- 사용 저장소: 2개

다른 이름: 가중치를 버킷으로 나눠 H2D·broadcast·엔진 reload 를 이중 버퍼로 겹치는 RL 가중치 동기화 / 학습→롤아웃 가중치 동기화를 고정 크기 버킷 2개(송·수신 겹치기)로 스트리밍 브로드캐스트

## 사례

### [MoonshotAI/checkpoint-engine](../../analyses/MoonshotAI__checkpoint-engine.md)

- 근거: [checkpoint_engine/ps.py · ParameterServer._update_per_bucket](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/ps.py), [checkpoint_engine/ps.py · ParameterServer._detect_bucket_size](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/ps.py)
- 효과: claim: Kimi-K2 1T 수천 GPU 약 20초, 보고서 기준 30초 미만; source: README.md; conditions: FP8, vLLM
- 학습에 쓰는 법: 동일 GPU 에 학습·추론을 같이 둔 RL 에서 매 반복 가중치 갱신 시간을 수 초로 줄인다.
- 함정: 가장 큰 텐서가 남은 메모리/3 보다 크면 h2d 버퍼를 끄고 직렬 모드로 후퇴(_detect_bucket_size)
- 함정: 매 버킷 all_reduce(ret_code)+synchronize 로 실패를 조기 감지 — 그만큼 버킷마다 동기 비용
- 함정: GPU 를 NUMA 노드에 고정해야 H2D 속도가 안정

```
buffer = torch.empty(bucket_size * 2, dtype=torch.uint8, device=...)
handle = ipc_handler.export(buffer)         # 엔진과 CUDA IPC 공유
start = gidx % 2 * bucket_size              # 이중 버퍼 핑퐁
buffer_b.data.copy_(h2d_buffer[: bucket.size])
dist.broadcast(buffer_b, src=receiver_rank, group=ranks_group)
socket.send_pyobj(_to_named_tensor(bucket.items, gidx % 2 * bucket_size))
```

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [verl/checkpoint_engine/nccl_checkpoint_engine.py · NCCLCheckpointEngine](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/nccl_checkpoint_engine.py), [verl/checkpoint_engine/README.md · Supported Backends](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/README.md)
- 학습에 쓰는 법: 분리형(학습·롤아웃 다른 GPU) 비동기 RL 에서 스텝마다 전체 가중치 사본 없이 동기화
- 함정: 텐서 메타데이터는 zmq 부채널, 페이로드만 NCCL
- 함정: sharded_nixl 은 학습 랭크가 자기 샤드만 롤아웃 TP/EP 소유자에게 직접 WRITE(학습 측 all-gather 없음), 버킷 배치는 한 번 계산해 캐시

```
bucket_size (int): Bucket size in bytes to transfer multiple weights at one time. Note that we use
    two buffer to send and recv weights at same time, so the device memory overhead is 2 * bucket_size.
self.send_buf = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")
self.recv_buf = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")
```

