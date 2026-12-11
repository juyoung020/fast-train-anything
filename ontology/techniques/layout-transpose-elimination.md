# 서로 역인 permute/transpose 쌍 우회 제거, permute를 원소별 층 입력 쪽으로 이동해 상쇄 기회 확대 (`layout-transpose-elimination`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [ARM-software/armnn](../../analyses/ARM-software__armnn.md)

- 근거: [src/armnn/optimizations/OptimizeInversePermutes.hpp · OptimizeInversePermutesImpl::Run](https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/OptimizeInversePermutes.hpp), [src/armnn/optimizations/MovePermuteUp.hpp · MovePermuteUpImpl](https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/MovePermuteUp.hpp)
- 학습에 쓰는 법: NCHW/NHWC 변환이 섞인 관측 전처리·정책 그래프에서 역전치 쌍을 찾아 제거
- 함정: 이동 가능한 층 종류(원소별 등)만 permute를 위로 올릴 수 있음

```
if (child->IsInverse(*PolymorphicDowncast<PermuteType*>(&base)))
{
    // Bypass both layers. Child will be removed as it's left unconnected.
    child->GetOutputSlot().MoveAllConnections(*base.GetInputSlot(0).GetConnectedOutputSlot());
}
```

