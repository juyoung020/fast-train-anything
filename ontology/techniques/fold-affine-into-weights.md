# 정규화층의 채널 스케일(·편향)을 바로 뒤 Linear 가중치에 접어 넣어 실행 연산 제거 (`fold-affine-into-weights`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`, `numerical-drift`
- 사용 저장소: 3개

다른 이름: BatchNorm을 conv/depthwise 가중치·바이어스에 접기 / conv/linear 뒤의 BatchNorm·scale·bias·add, 앞의 pad를 가중치·바이어스·패딩 인자에 상수 접기 / 정규화층의 채널 스케일(·편향)을 바로 뒤 Linear 가중치에 접어 넣어 실행 연산 제거

## 사례

### [ARM-software/armnn](../../analyses/ARM-software__armnn.md)

- 근거: [src/armnn/optimizations/FuseBatchNorm.hpp · FuseBatchNorm::Run](https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/FuseBatchNorm.hpp)
- 학습에 쓰는 법: 배포 전 정규화층을 앞 층 가중치에 접는다
- 함정: 주석의 식(std - epsilon)은 코드(sqrt(var+eps))와 다름 — 주석을 믿지 말 것

```
T mult = gammaVector[cOut] / static_cast<T>(sqrtf(varianceVector[cOut] + epsilon));
fusedWeightsVector[weightsIdx] = mult * weightsVector[weightsIdx];
//  fusedBias = (gamma * (bias - mean)) / (variance - epsilon) + beta;
```

### [apple/coremltools](../../analyses/apple__coremltools.md)

- 근거: [coremltools/converters/mil/mil/passes/defs/optimize_conv.py · fuse_conv_batchnorm / fuse_conv_bias / fuse_conv_scale / fuse_pad_conv](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/converters/mil/mil/passes/defs/optimize_conv.py), [coremltools/converters/mil/mil/passes/defs/optimize_linear.py · fuse_linear_bias / fuse_matmul_weight_bias](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/converters/mil/mil/passes/defs/optimize_linear.py)
- 학습에 쓰는 법: 배포용 정책 내보내기 전 정규화·바이어스·관측 정규화(평균/표준편차)를 첫 Linear에 접는다
- 함정: 상수 operand 일 때만 가능, 접은 뒤 출력 dtype이 바뀌지 않게 검사

```
class fuse_linear_bias(AbstractGraphPass):
    Convert linear + add/sub to a single linear by updating the weight and bias
    def apply(self, prog):
        for f in prog.functions.values():
            block_changed = True
            while block_changed:          # 고정점까지 반복
                block_changed = self._fuse_linear_bias_block(f)
```

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- 근거: [fake_quant/rotation_utils.py · fuse_ln_linear / fuse_layer_norms](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py)
- 학습에 쓰는 법: 추론 전용 정책 그래프에서 정규화 스케일·관측 정규화 상수를 첫 Linear 에 접어 연산과 메모리 왕복을 줄인다
- 함정: 같은 정규화를 공유하는 q/k/v·gate/up 모두에 접어야 함

```
linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)
linear.bias.data = linear.bias.data.double() + torch.matmul(W_, layernorm.bias.double())
```

