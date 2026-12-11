# 샤드 순서 셔플 + 고정 크기 버퍼에서 무작위로 꺼내는 스트리밍 셔플(시작 시 initial 만 채우고 바로 출력) (`streaming-shuffle-buffer`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [webdataset/webdataset](../../analyses/webdataset__webdataset.md)

- 근거: [src/webdataset/filters.py · _shuffle / detshuffle](https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/filters.py)
- 학습에 쓰는 법: 리플레이·궤적 스트림을 메모리 상한 안에서 섞을 때 버퍼 크기로 무작위성과 메모리를 맞바꾼다
- 함정: 시드 없으면 pid+시각으로 시드 → 재현 불가, 재현이 필요하면 detshuffle
- 함정: 시작 직후는 덜 무작위(initial 작음)

```
for sample in data:
    buf.append(sample)
    if len(buf) < bufsize:
        buf.append(next(data))   # 한 번에 둘 넣어 버퍼를 빨리 채움
    if len(buf) >= initial:
        yield pick(buf, rng)
```

