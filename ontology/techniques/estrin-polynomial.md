# 고차 다항식을 Horner 대신 Estrin 방식(2의 거듭제곱 부분 트리) 으로 평가해 FMA 의존 사슬 단축 (`estrin-polynomial`)

- 분류: `precision`
- 병목: `latency-bound`
- 사용 저장소: 1개

## 사례

### [google/highway](../../analyses/google__highway.md)

- 근거: [hwy/contrib/math/math-inl.h · Estrin](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/math/math-inl.h)
- 학습에 쓰는 법: 활성화·보상 함수의 다항 근사(exp/tanh) 를 Estrin 으로 바꿔 지연 사슬 절반
- 함정: Horner 와 반올림 오차 분포가 달라 ULP 재검증 필요

```
// Estrin's Scheme is a faster method for evaluating large polynomials on
// super scalar architectures. It works by factoring the Horner's Method
// polynomial into power of two sub-trees that can be evaluated in parallel.
```

