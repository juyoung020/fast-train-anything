# Choose Winograd F(2,3)/F(4,3)/F(6,3), im2col-GEMM, or direct convolution by channel count and options (`winograd-tile-selection`)

- Category: `algo-selection`
- Bottleneck: `compute-bound`, `numerical-drift`
- Repositories: 1

Also known as: Choose among Winograd F(2,3)/F(4,3)/F(6,3), im2col-GEMM and direct convolution by channel count and options

## Cases

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- Evidence: [src/layer/arm/convolution_arm.cpp · Convolution_arm::forward (prefer_winograd23/43/63)](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/convolution_arm.cpp)
- Use in training: In 3x3 convolution observation encoders (image policies), branch the algorithm per channel count and check accuracy against a reference
- Pitfalls: Large tiles (F(6,3)) need fewer multiplies but have larger transform constants that raise error in fp16 and int8 - the int8 version is a separate file
- Pitfalls: With few channels the transform cost exceeds the gain, so direct convolution is better (num_input>=8 condition)

```
bool prefer_winograd = (...) && (num_input >= 8 || num_output >= 8);
if (opt.use_winograd_convolution && prefer_winograd && kernel_w == 3 && ... stride_w == 1)
if ((opt.use_sgemm_convolution && prefer_sgemm) || (kernel_w == 1 && kernel_h == 1))
```

