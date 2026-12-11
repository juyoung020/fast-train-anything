# 모델을 조각으로 나눠 조각마다 다른 오프셋에 바깥(outer) 동기화, 동기화는 별도 스트림에서 sync_delay 스텝만큼 늦게 적용해 계산과 겹침 (`streaming-diloco-fragment-sync`)

- 분류: `communication-overlap`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/torchft](../../analyses/meta-pytorch__torchft.md)

- 근거: [torchft/local_sgd.py · _StreamingDiLoCoFragment (fragment_sync_offset, fragment_sync_delay, fragment_update_alpha, should_quantize, _stream)](https://github.com/meta-pytorch/torchft/blob/a863f8b6b3d8347e71b9265e4ab07489136cda88/torchft/local_sgd.py)
- 학습에 쓰는 법: 느린 노드 간 망(데이터센터 간)에서 전체 동기 DDP 대신 H 스텝마다 조각별 평균.
- 함정: sync_delay 동안 오래된 의사-기울기를 적용 — fragment_update_alpha 로 섞는다

```
if fragment_sync_offset > sync_every:
    raise ValueError("Fragment must be synced once before `sync_every` steps")
self._stream = torch.cuda.Stream() ...  # Recorded on `_stream` to wait for allreduce to finish
```

