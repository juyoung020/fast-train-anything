# 무작위 뒤집기 대신 첫 에폭 무작위 후 홀수 에폭마다 전체 반전(교대 뒤집기) (`alternating-flip-augmentation`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · CifarLoader.__iter__](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 학습에 쓰는 법: 연속 두 에폭이 정확히 반대 방향을 보게 해 증강 다양성을 높이면서 난수·마스크 비용을 없앤다.

```
if self.epoch % 2 == 1: images = images.flip(-1)
```

