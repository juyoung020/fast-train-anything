# Constant-fold BatchNorm/scale/bias/add after conv/linear and preceding pad into weights, bias, and padding arguments (`fold-affine-into-weights`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`, `numerical-drift`
- Repositories: 3

Also known as: Constant-fold BatchNorm, scale, bias, add after conv/linear and pad before them into weight, bias, and padding arguments / Fold BatchNorm into conv/depthwise weights and bias / Fold the normalization layer's per-channel scale (and bias) into the weights of the Linear right after it to remove a runtime operation

## Cases

### [ARM-software/armnn](../../analyses/ARM-software__armnn.md)

- Evidence: [src/armnn/optimizations/FuseBatchNorm.hpp · FuseBatchNorm::Run](https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/FuseBatchNorm.hpp)
- Use in training: Fold normalization layers into preceding layer weights before deployment
- Pitfalls: The comment formula (std - epsilon) differs from the code (sqrt(var+eps)) - do not trust the comment

```
T mult = gammaVector[cOut] / static_cast<T>(sqrtf(varianceVector[cOut] + epsilon));
fusedWeightsVector[weightsIdx] = mult * weightsVector[weightsIdx];
//  fusedBias = (gamma * (bias - mean)) / (variance - epsilon) + beta;
```

### [apple/coremltools](../../analyses/apple__coremltools.md)

- Evidence: [coremltools/converters/mil/mil/passes/defs/optimize_conv.py · fuse_conv_batchnorm / fuse_conv_bias / fuse_conv_scale / fuse_pad_conv](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/converters/mil/mil/passes/defs/optimize_conv.py), [coremltools/converters/mil/mil/passes/defs/optimize_linear.py · fuse_linear_bias / fuse_matmul_weight_bias](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/converters/mil/mil/passes/defs/optimize_linear.py)
- Use in training: Before exporting a policy for deployment, fold normalization, bias, and observation normalization (mean/std) into the first Linear
- Pitfalls: Only possible for constant operands; checks output dtype is unchanged after folding

```
class fuse_linear_bias(AbstractGraphPass):
    Convert linear + add/sub to a single linear by updating the weight and bias
    def apply(self, prog):
        for f in prog.functions.values():
            block_changed = True
            while block_changed:          # iterate to fixed point
                block_changed = self._fuse_linear_bias_block(f)
```

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- Evidence: [fake_quant/rotation_utils.py · fuse_ln_linear / fuse_layer_norms](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py)
- Use in training: In an inference-only policy graph, fold normalization scales and observation-normalization constants into the first Linear to cut operations and memory round trips
- Pitfalls: It must be folded into all of q/k/v and gate/up that share the same normalization

```
linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)
linear.bias.data = linear.bias.data.double() + torch.matmul(W_, layernorm.bias.double())
```

