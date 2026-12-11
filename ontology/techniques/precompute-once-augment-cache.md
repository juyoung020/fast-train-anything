# 정규화·뒤집기·반사 패딩을 첫 에폭에 한 번만 계산해 캐시, 이후 에폭은 잘라내기만 (`precompute-once-augment-cache`)

- 분류: `preprocessing-reduction`
- 병목: `memory-bandwidth`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · CifarLoader.__iter__](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 학습에 쓰는 법: 결정적 전처리는 에폭마다 반복하지 말고 한 번만, 확률적 부분만 매 스텝.
- 함정: 캐시 메모리 = 데이터셋 × (정규화+패딩) — 큰 데이터셋엔 부적합

```
if self.epoch == 0:
    images = self.proc_images["norm"] = self.normalize(self.images)
    if self.aug.get("flip", False): images = self.proc_images["flip"] = batch_flip_lr(images)
    if pad > 0: self.proc_images["pad"] = F.pad(images, (pad,)*4, "reflect")
```

