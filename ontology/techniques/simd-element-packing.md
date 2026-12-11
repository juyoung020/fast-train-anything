# 채널 축을 SIMD 레지스터 폭(4/8)으로 묶는 elempack 저장 배치 (`simd-element-packing`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `instruction-throughput`, `uncoalesced-access`
- 사용 저장소: 2개

다른 이름: 블록 메모리 형식 nChw16c(AVX-512)·nChw8c(AVX2) — 채널을 벡터 폭으로 묶어 연속 배치 / 채널 축을 SIMD 레지스터 폭(4/8)으로 묶는 elempack 저장 배치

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

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- 근거: [doc/common_concepts/understanding_memory_formats.md · Blocked Layout](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/common_concepts/understanding_memory_formats.md)
- 학습에 쓰는 법: CPU 합성곱 관측 인코더는 블록 형식을 유지하고 경계에서만 reorder
- 함정: 프레임워크 텐서(nchw) 와 오갈 때 reorder 비용 — 연속된 연산 사이에서는 블록 형식 유지

```
In order to achieve better vectorization and cache reuse oneDNN
introduces blocked layout that splits one or several dimensions into the blocks
```

