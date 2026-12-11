# 탐색 중 측정은 빠르게 하고, 상위 후보(기본 8개)만 별도 작업자 프로세스에서 표준 반복으로 다시 재서 우연히 빠르게 찍힌 설정을 걸러냄 (`rebenchmark-suspicious-finalists`)

- 분류: `autotuning`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [pytorch/helion](../../analyses/pytorch__helion.md)

- 근거: [helion/autotuner/base_search.py · _FINAL_REBENCHMARK_TOP_K_DEFAULT](https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/helion/autotuner/base_search.py)
- 학습에 쓰는 법: 자체 튜너에서도 최종 상위 몇 개만 격리 재측정해 측정 잡음에 속지 않기
- 함정: 재측정은 후보마다 새 프로세스를 띄워 비쌈

```
# Use the standard do_bench effort for confirmation instead of the adaptive
# rebenchmark repeat, which can amplify a single optimistic subprocess timing.
```

