# 프로세스 간 동기화를 IPC 이벤트(launch 시 호스트 장벽) 대신 대칭 메모리 카운터를 증가/바쁜 대기하는 장치 측 신호로 (`device-side-signal-sync`)

- 분류: `thread-sync-reduction`
- 병목: `communication`, `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- 근거: [xformers/ops/sequence_parallel_fused_ops.py · _FusedSequenceParallel (docstring, symm_mem.put_signal / wait_signal / memset32)](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/sequence_parallel_fused_ops.py)
- 학습에 쓰는 법: 다중 GPU 학습에서 통신 동기화를 장치 안으로 옮겨 launch 가 비동기로 남게 한다
- 함정: 대기 커널을 별도 고우선순위 스트림(priority=-1)에서 돌려 계산 스트림을 막지 않게 함
- 함정: 바쁜 대기 커널은 SM 하나를 점유 — 타임아웃 필수

```
# IPC events require signaling between processes at launch time ...
# This signaling means that _launching_ our fused operation becomes a synchronization barrier
with torch.cuda.stream(self.memcpy_wait_stream):
    symm_mem.wait_signal(dst_rank, OP_FINISHED_CHANNEL, timeout_ms=...)
with torch.cuda.stream(self.memcpy_stream):
    for bs, si in zip(buffers[dst_rank], scattered_inputs): bs[self.my_rank].copy_(si)
```

