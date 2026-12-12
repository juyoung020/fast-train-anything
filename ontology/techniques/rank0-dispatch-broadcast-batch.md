# DataLoaderDispatcher — rank0 만 데이터셋을 읽고 num_processes 배치를 이어붙여 구조를 broadcast_object_list… (`rank0-dispatch-broadcast-batch`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: DataLoaderDispatcher — rank0 만 데이터셋을 읽고 num_processes 배치를 이어붙여 구조를 broadcast_object_list 로 알린 뒤 텐서를 broadcast·분할

## 사례

### [huggingface/accelerate](../../analyses/huggingface__accelerate.md)

- 근거: [src/accelerate/data_loader.py · DataLoaderDispatcher._fetch_batches / __iter__](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/data_loader.py)
- 학습에 쓰는 법: 샤딩 못 하는 스트리밍 데이터셋에서 중복 읽기를 피할 때
- 함정: rank0 이 전처리 병목이 되고 매 배치 pickle 브로드캐스트(호스트 동기화)가 생김 — 반복 가능 데이터셋·스트리밍처럼 샤딩 불가할 때만
- 함정: TP 는 같은 배치를 복제해 보냄

```
if self.state.process_index == 0:
    ...
    for _ in range(self.state.num_processes):
        batches.append(next(iterator))
...
broadcast_object_list(batch_info)
```

