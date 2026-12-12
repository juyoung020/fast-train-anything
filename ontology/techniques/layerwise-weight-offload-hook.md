# AlignDevicesHook — 모듈 forward 직전 weights_map(CPU/디스크)에서 실행 장치로 가중치를 올리고 직후 meta 로 되돌려 (`layerwise-weight-offload-hook`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `pcie-transfer`
- 사용 저장소: 1개

다른 이름: AlignDevicesHook — 모듈 forward 직전 weights_map(CPU/디스크)에서 실행 장치로 가중치를 올리고 직후 meta 로 되돌려, GPU 에는 한 모듈분 가중치만 상주

## 사례

### [huggingface/accelerate](../../analyses/huggingface__accelerate.md)

- 근거: [src/accelerate/hooks.py · AlignDevicesHook.pre_forward / post_forward](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/hooks.py)
- 학습에 쓰는 법: GPU 에 안 들어가는 모델로 평가·보상 모델 추론을 돌릴 때(학습 루프 핫패스엔 부적합)
- 함정: 동기 복사·프리페치 없음 — 처리량이 PCIe 대역폭에 묶여 학습보다 추론·평가용
- 함정: 묶인(tied) 가중치는 별도 추적해야 중복 적재가 안 됨

```
A generic `ModelHook` that ensures inputs and model weights are on the same device for the forward pass of the
associated module, potentially offloading the weights after the forward pass.
```

