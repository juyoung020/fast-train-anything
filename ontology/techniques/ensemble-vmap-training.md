# 모델 앙상블 N 개의 손실·기울기를 filter_vmap 한 번으로 동시 계산 (`ensemble-vmap-training`)

- 분류: `parallelism-data`
- 병목: `gpu-idle`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- 근거: [pancax/optimizers.py · AbstractOptimizer._ensemble_step (eqx.filter_vmap(eqx.filter_value_and_grad(...), in_axes=(eqx.if_array(0), eqx.if_array(0), None)))](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/optimizers.py)
- 학습에 쓰는 법: 작은 네트워크 여러 개(시드 다른 정책·가치망)를 따로 돌리지 말고 vmap 으로 묶어 GPU 를 채운다.
- 함정: 앙상블 축이 매개변수·옵티마이저 상태 모두에 붙어 메모리 N 배

```
loss_and_grads = eqx.filter_vmap(
    eqx.filter_value_and_grad(
...
    in_axes=(eqx.if_array(0), eqx.if_array(0), None)
```

