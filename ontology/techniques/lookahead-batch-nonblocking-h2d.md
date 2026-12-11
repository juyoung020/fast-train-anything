# DataLoaderShard 가 한 배치 앞서 next() 를 부르고 현재 배치는 non_blocking 으로 GPU 에 보내 H2D 와 다음 배치 읽기를 겹침 (`lookahead-batch-nonblocking-h2d`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `gpu-idle`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [huggingface/accelerate](../../analyses/huggingface__accelerate.md)

- 근거: [src/accelerate/data_loader.py · DataLoaderShard.__iter__](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/data_loader.py)
- 학습에 쓰는 법: 학습 루프 데이터 공급 대기를 줄이는 기본값
- 함정: non_blocking 은 pin_memory=True 일 때만 실제 비동기
- 함정: 한 배치 앞서 읽는 이유는 원래 '끝 감지'(end_of_dataloader) — 겹침은 부수 효과

```
current_batch = send_to_device(current_batch, self.device, non_blocking=self._non_blocking)
self._update_state_dict()
next_batch = next(dataloader_iter)
...
yield current_batch
```

