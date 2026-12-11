# 채널 축을 SIMD 레지스터 폭(4/8)으로 묶는 elempack 저장 배치 (`simd-element-packing`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- 근거: [docs/developer-guide/element-packing.md · packing style convention](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/element-packing.md), [src/option.h · Option::use_packing_layout](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/option.h)
- 학습에 쓰는 법: CPU 시뮬·정책 추론에서 개체/채널 축을 float32x4 단위로 묶어 한 레지스터 = 4개체로 처리
- 함정: 채널 수가 elempack 배수가 아니면 0 패딩 또는 pack1 경로로 떨어져 별도 커널(pack1to4, pack4to1)이 필요
- 함정: 레이어 사이 packing이 달라지면 convert_packing 복사가 생김 — 그래프 전체가 같은 pack을 쓰게 맞춘다

```
// w=2 h=3 c=4 elempack=1  ->  w=2 h=3 c=1 elempack=4
(0,6,12,18) (1,7,13,19)
(2,8,14,20) (3,9,15,21)
outw = (w + elempack - 1) / elempack;   // 나머지는 0 패딩
```

