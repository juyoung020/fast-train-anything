# 그래프 패턴 매칭으로 Conv+BatchNorm 가중치 접기, 활성화·MatMul+Add·Sigmoid*Mul 융합 (`kernel-fusion-pattern-rewrite`)

- 분류: `kernel-fusion`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [onera/acetone](../../analyses/onera__acetone.md)

- 근거: [src/acetone_nnet/pattern_matching/patterns/FuseConvBatchNorm.py · alpha = scale[z] / np.sqrt(var[z] + epsilon)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/pattern_matching/patterns/FuseConvBatchNorm.py), [src/acetone_nnet/pattern_matching/PatternMatcher.py · match](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/pattern_matching/PatternMatcher.py)
- 학습에 쓰는 법: 정규화 층을 가중치에 접어 넣고 활성화를 앞 층에 합쳐 추론 시 중간 텐서 왕복을 줄인다
- 함정: BN 접기는 부동소수 연산 순서를 바꿔 원본과 비트 일치가 깨질 수 있음(그래서 optimization 플래그로 선택)

```
alpha = scale[z] / np.sqrt(var[z] + epsilon)
weights[z, :, :, :] = alpha * weights[z, :, :, :]
biases[z] = alpha * biases[z] + B
```

