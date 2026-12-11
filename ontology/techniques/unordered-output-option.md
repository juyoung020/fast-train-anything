# in_order=False 면 먼저 끝난 결과를 바로 내보내 느린 표본(꼬리)이 뒤 표본을 막지 않게, True 면 정렬 스레드가 사전 버퍼로 순서 복원 (`unordered-output-option`)

- 분류: `scheduling-batching`
- 병목: `straggler`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- 근거: [torchdata/nodes/map.py · _sort_worker](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/map.py)
- 학습에 쓰는 법: 비동기 액터에서 먼저 끝난 env 결과부터 처리(꼬리 지연 제거)
- 함정: 순서 무관 모드는 재현성이 깨짐(재개 시 정확히 같은 순서 아님)

```
if idx == cur_idx:
    out_q.put((item, cur_idx), block=False); cur_idx += 1
else:
    buffer[idx] = item
while cur_idx in buffer:
    out_q.put((buffer.pop(cur_idx), cur_idx), block=False); cur_idx += 1
```

