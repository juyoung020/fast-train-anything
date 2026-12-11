# 패킹 행의 attention_mask 에 샘플 번호(1,2,3..)를 넣고 cu_seqlens 로 바꿔 샘플 간 주의 차단 (`neat-packing-segment-ids`)

- 분류: `data-pipeline`
- 병목: `compute-bound`, `correctness-risk`
- 사용 저장소: 1개

## 사례

### [hiyouga/LlamaFactory](../../analyses/hiyouga__LlamaFactory.md)

- 근거: [src/llamafactory/model/model_utils/packing.py · get_seqlens_in_batch / get_unpad_data](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/packing.py)
- 학습에 쓰는 법: 패킹해도 샘플끼리 서로 보지 않게 해 오염 없이 패딩만 제거
- 함정: .item() 과 nonzero 가 매 스텝 호스트 동기화를 일으킴(추정 비용 작음)

```
# input [[1, 1, 2, 2, 2, 0], [1, 2, 2, 3, 3, 3]]  -> output [2, 3, 1, 2, 3]
max_num = torch.max(attention_mask).item()
cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
```

