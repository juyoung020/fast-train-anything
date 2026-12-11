# 이전 동기화 대비 바뀐 원소의 위치(int32)+값만 전송하고 해시 체크섬 (`sparse-delta-weight-sync`)

- 분류: `communication-overlap`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [verl/checkpoint_engine/delta_sync/encode.py · DeltaFlush / checksum](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/checkpoint_engine/delta_sync/encode.py)
- 학습에 쓰는 법: bf16 업데이트로 실제 바뀐 원소가 적을 때 가중치 전송량을 nnz 비례로 줄인다
- 함정: 위치 blob 도 GPU 에 둠(호스트 왕복은 순수 오버헤드)

```
One layout: a uint8 positions blob (``indices`` encoding -- int32 absolute
positions, 4 bytes / nnz) plus a parameter-dtype values tensor
p = int(torch.hash_tensor(positions).item()) if positions.numel() else 0
```

