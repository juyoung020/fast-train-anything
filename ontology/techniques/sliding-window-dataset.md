# 시계열을 (batch, seq, window, dim) 창으로 미리 펼치고 녹화 경계를 넘지 않게 (`sliding-window-dataset`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`
- 사용 저장소: 1개

## 사례

### [tonegas/nnodely](../../analyses/tonegas__nnodely.md)

- 근거: [src/nnodely/core/dataloader.py · DataLoader](https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/src/nnodely/core/dataloader.py)
- 학습에 쓰는 법: 시스템 식별용 시퀀스 데이터를 학습 전에 창으로 펼쳐 학습 중 인덱싱 비용을 없앤다.
- 함정: 짧은 녹화는 on_short='skip' 아니면 예외

```
No window spans two recordings
```

