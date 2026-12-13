# PV-tuning: backprop continuous params (codebooks, scales), reassign discrete codes by beam search along dequantized weight update direction (mixable with straight-through) (`straight-through-pv-tuning`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `sample-efficiency`
- Repositories: 1

Also known as: PV-tuning - continuous parameters (codebook, scale) by backprop, discrete codes reassigned by beam search along the update direction of the dequantized weights (can be mixed with straight-through estimation)

## Cases

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- Evidence: [src/pv_optimizer.py · StraightThroughAdamW](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/pv_optimizer.py)
- Use in training: A framework that alternates continuous and discrete optimization when putting discrete variables (quantization codes, discrete structure) into training
- Pitfalls: delta_decay 1 is direct optimization, 0 is standard straight-through (STE) - mixed by intermediate values

```
class ParameterRole(Enum):
    QUANTIZED_PARAMETER = auto()
    QUANTIZED_REPRESENTATION_PARAMETER = auto()  # codebooks or scales
    NON_QUANTIZED_PARAMETER = auto()
```

