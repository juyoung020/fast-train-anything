# Blocked memory formats nChw16c (AVX-512) / nChw8c (AVX2): channels grouped by vector width, contiguous (`simd-element-packing`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `instruction-throughput`, `uncoalesced-access`
- Repositories: 2

Also known as: Blocked memory formats nChw16c (AVX-512) and nChw8c (AVX2) - lay out channels contiguously grouped by vector width / elempack storage layout that groups the channel axis by SIMD register width (4/8)

## Cases

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- Evidence: [docs/developer-guide/element-packing.md · packing style convention](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/element-packing.md), [src/option.h · Option::use_packing_layout](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/option.h)
- Use in training: In CPU sim and policy inference, group the entity/channel axis in float32x4 units to process 4 entities per register
- Pitfalls: If the channel count is not a multiple of elempack, it falls to zero padding or the pack1 path, which needs separate kernels (pack1to4, pack4to1)
- Pitfalls: If packing differs between layers, a convert_packing copy appears - match the whole graph to the same pack

```
// w=2 h=3 c=4 elempack=1  ->  w=2 h=3 c=1 elempack=4
(0,6,12,18) (1,7,13,19)
(2,8,14,20) (3,9,15,21)
outw = (w + elempack - 1) / elempack;   // remainder is zero-padded
```

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- Evidence: [doc/common_concepts/understanding_memory_formats.md · Blocked Layout](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/common_concepts/understanding_memory_formats.md)
- Use in training: Keep the blocked format for the CPU convolutional observation encoder and reorder only at the boundaries
- Pitfalls: Reorder cost when moving to and from framework tensors (nchw) - keep the blocked format between consecutive operations

```
In order to achieve better vectorization and cache reuse oneDNN
introduces blocked layout that splits one or several dimensions into the blocks
```

