# quant_delay_steps 동안은 원본값을 통과시키고 그 뒤 양자화값으로 전환(지연 양자화) (`quantization-aware-training-fake-quant`)

- 분류: `quantization`
- 병목: `correctness-risk`
- 사용 저장소: 2개

다른 이름: QAT — 학습 중 가중치(그룹별)·활성(토큰별)을 가짜 양자화(양자화→역양자화)하고 기울기는 직선 통과로 흘려 배포 시 정수 모델과 수치 일치 / quant_delay_steps 동안은 원본값을 통과시키고 그 뒤 양자화값으로 전환(지연 양자화)

## 사례

### [Xilinx/brevitas](../../analyses/Xilinx__brevitas.md)

- 근거: [src/brevitas/core/quant/delay.py · _DelayQuant.forward](https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/quant/delay.py)
- 학습에 쓰는 법: 부동소수 학습으로 먼저 수렴시킨 뒤 양자화를 켜는 QAT 일정
- 함정: 카운터가 상태 사전(state_dict)에 저장되지 않으면 재개 시 지연이 다시 시작 — _load_from_state_dict 처리 확인

```
if self.quant_delay_steps > 0:
    self.quant_delay_steps = self.quant_delay_steps - 1
    return x          # 아직 양자화 안 함
else:
    return y
```

### [pytorch/ao](../../analyses/pytorch__ao.md)

- 근거: [torchao/quantization/qat/utils.py · _fake_quantize_per_channel_group / _fake_quantize_per_token](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/quantization/qat/utils.py), [torchao/quantization/qat/fake_quantizer.py · FakeQuantizer](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/quantization/qat/fake_quantizer.py)
- 학습에 쓰는 법: 저비트로 배포할 정책은 마지막 학습 구간에 QAT 를 켜 PTQ 정확도 손실을 학습으로 흡수
- 함정: 학습 때 가짜 양자화 설정(그룹 크기·대칭 여부)이 배포 커널과 정확히 같아야 함

