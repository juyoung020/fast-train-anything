# 작은 대리모델로 배치 손실 상위 절반만 골라 큰 모델 학습(대리모델은 4스텝에 1번만 역전파) (`proxy-model-hard-example-selection`)

- 분류: `preprocessing-reduction`
- 병목: `compute-bound`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench96_faster.py · train_proxy](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench96_faster.py)
- 효과: claim: 96% 34.7s(legacy) → 27.3s; source: README.md; conditions: A100, 대리모델 폭 32/64/64 깊이 2
- 학습에 쓰는 법: 리플레이 버퍼·데이터셋에서 싼 모델의 손실로 유익한 샘플만 큰 모델에 넣어 계산량 절감(우선순위 샘플링의 대리모델판).
- 함정: 마스크는 대리모델 실행에서 미리 만들어 큰 모델 학습 때 순서대로 소비 — 데이터 순서 시드가 같아야 함

```
if current_steps % 4 == 0:   # Skip every other backward pass
    mask[loss1.argsort()[-hyp['opt']['batch_size_masked']:]] = True
    loss = (loss1 * mask.float()).sum(); loss.backward(); optimizer.step()
else:
    with torch.no_grad(): ... mask[loss1.argsort()[-512:]] = True
```

