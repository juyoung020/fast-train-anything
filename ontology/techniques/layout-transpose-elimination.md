# Remove mutually inverse permute/transpose pairs; sink permutes toward elementwise layer inputs to expose cancellations (`layout-transpose-elimination`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Bypass and remove mutually inverse permute/transpose pairs; move permutes toward elementwise layer inputs to expand cancellation opportunities

## Cases

### [ARM-software/armnn](../../analyses/ARM-software__armnn.md)

- Evidence: [src/armnn/optimizations/OptimizeInversePermutes.hpp · OptimizeInversePermutesImpl::Run](https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/OptimizeInversePermutes.hpp), [src/armnn/optimizations/MovePermuteUp.hpp · MovePermuteUpImpl](https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/MovePermuteUp.hpp)
- Use in training: Find and remove inverse transpose pairs in observation-preprocessing/policy graphs that mix NCHW/NHWC
- Pitfalls: Only movable layer types (elementwise etc.) can have permutes hoisted

```
if (child->IsInverse(*PolymorphicDowncast<PermuteType*>(&base)))
{
    // Bypass both layers. Child will be removed as it's left unconnected.
    child->GetOutputSlot().MoveAllConnections(*base.GetInputSlot(0).GetConnectedOutputSlot());
}
```

