# 부동소수 덧셈 순서·atomicAdd로 축약 결과가 달라짐을 보여 결정성·정밀도 정책을 정하기 (`reduction-order-nondeterminism`)

- 분류: `verification`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- 근거: [lecture_009/nondeterminism.py · sum(numbers) vs sum(reversed(numbers))](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/nondeterminism.py), [lecture_009/accuracy.py · 1000 + 1e-3 in fp32 vs fp16](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_009/accuracy.py)
- 학습에 쓰는 법: 보상·손실 축약을 고정 순서 트리로 하고 fp32 누산 — 재현성 테스트 전제
- 함정: atomicAdd 최종 합(reduce_coarsening.cu)은 실행마다 순서가 달라 비트 결정성 깨짐
- 함정: fp16 누산: 1000+0.001 = 1000

```
numbers = [1e-20] * 10 + [1e20, -1e20]
# 0.0 9.999999999999997e-20
print(sum(numbers), sum(reversed(numbers)))
```

