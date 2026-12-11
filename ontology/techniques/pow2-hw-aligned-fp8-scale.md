# FP8 스케일을 2^ceil(log2 s) 또는 장치가 지원하는 고정 스케일 집합(16^k 등)으로 올림해 스케일 곱을 지수 비트 조정으로 대체 (`pow2-hw-aligned-fp8-scale`)

- 분류: `quantization`
- 병목: `compute-bound`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [intel/neural-compressor](../../analyses/intel__neural-compressor.md)

- 근거: [neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py · ScaleToPow2.calc](https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py), [neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py · ScaleToHwAligned.calc](https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py)
- 학습에 쓰는 법: FP8 학습·추론에서 스케일을 2의 거듭제곱으로 두면 역양자화가 지수 덧셈이 되어 비트 정확히 재현되고 반올림 오차 누적이 줄어듦(MX 공유 지수와 같은 발상)
- 함정: 올림(ceil)이라 항상 범위가 넉넉해 넘침은 없지만 최대 2배까지 정밀도를 버림
- 함정: Gaudi 에선 cguid 전용 연산(calculate_scale_for_cast)으로 같은 계산을 장치에서 처리 — 일반 GPU 에는 해당 없음

```
def calc(self, scale):
    scale_pow2 = torch.exp2(torch.ceil(torch.log2(scale)))
...
# s = 16^ceil(log16(m)) = 2^(ceil(log2(m)/4)*4)
2.0 ** (torch.ceil(torch.log2(scale_pow2) / scale_factor) * scale_factor)
```

