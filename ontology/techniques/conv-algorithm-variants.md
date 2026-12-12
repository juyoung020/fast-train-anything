# 같은 층에 여러 구현(6중 루프, im2col+GEMM nn/nt/tn/tt (`conv-algorithm-variants`)

- 분류: `algo-selection`
- 병목: `cache-miss`, `compute-bound`
- 사용 저장소: 1개

다른 이름: 같은 층에 여러 구현(6중 루프, im2col+GEMM nn/nt/tn/tt, 채널 블록 직접, 간접 GEMM, Winograd F(2,2,3,3))을 두고 versions로 선택

## 사례

### [onera/acetone](../../analyses/onera__acetone.md)

- 근거: [src/acetone_nnet/generator/layers/convolution/README.md · From the slowest to the fastest](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/generator/layers/convolution/README.md), [src/acetone_nnet/templates/layers/Conv/template_Conv3x3_winograd.c.tpl · 3x3 Winograd F(2,2, 3,3) - Format HWC, Bloc K](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/templates/layers/Conv/template_Conv3x3_winograd.c.tpl)
- 학습에 쓰는 법: 추론 커널 후보 여럿을 같은 인터페이스로 두고 대상 HW에서 골라 쓰는 구조를 정책 추론 배포에 적용
- 함정: 블록 크기 최적값은 캐시 크기에 따라 다르므로 대상 HW에서 다시 재야 한다(문서 명시)

```
## Direct Convolution with channel blocks
On AVX512, best output channel is 64, input channel does not improve (thks to big cache).
Shall be evaluated on target HW with smaller caches.
```

