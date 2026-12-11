# 다시 안 읽을 데이터는 __ldcs/__stcs(streaming), L2에만 둘 데이터는 __stcg로 캐시 오염 방지 (`cache-hint-loads-stores`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/cuda_utils.cuh · load128cs / store128cs / store128cg](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh), [llmc/fused_classifier.cuh · fused_classifier_kernel5 (store128cs 로 dlogits 덮어쓰기)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/fused_classifier.cuh)
- 학습에 쓰는 법: 한 커널이 같은 행을 두 번 읽는 경우(softmax 최대·합 → 출력) 쓰기는 streaming으로 해서 두 번째 읽기가 L2에 맞게 한다.
- 함정: 효과는 GPU·크기 의존. dev/cuda 벤치로 확인하고 적용.

```
// reduce cache persistence for the overwritten logits
// to maximise probability that logits remain in cache between prepare_softmax and here
store128cs(logits + idx * P + i * x128::size, packed_logits_vec);
```

