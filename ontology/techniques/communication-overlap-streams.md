# all-gather 복사(전용 memcpy 스트림)와 순위별 matmul(두 계산 스트림 번갈아)을 겹침 (`communication-overlap-streams`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 1개

## 사례

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- 근거: [xformers/ops/sequence_parallel_fused_ops.py · allgather_and_linear / make_stream_factory](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/sequence_parallel_fused_ops.py)
- 학습에 쓰는 법: 받은 조각부터 바로 계산(조각별 matmul)해 통신 대기 동안 GPU 를 놀리지 않는다

```
self.second_stream = torch.cuda.Stream()
self.memcpy_stream = torch.cuda.Stream(priority=-1)
stream = [current_stream, self.second_stream][self.next_stream_idx]   # matmul 을 두 스트림에 번갈아
```

