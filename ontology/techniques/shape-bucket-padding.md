# 가변 크기 데이터를 2의 거듭제곱·10의 배수로 패딩하고 마스크로 무시해 jit 재컴파일 횟수를 로그 수준으로 (`shape-bucket-padding`)

- 분류: `jit-compilation`
- 병목: `recompilation`
- 사용 저장소: 1개

## 사례

### [google/vizier](../../analyses/google__vizier.md)

- 근거: [vizier/pyvizier/converters/padding.py · _padded_dimensions](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/pyvizier/converters/padding.py), [vizier/_src/algorithms/designers/gp_bandit.py · VizierGPBandit (_padding_schedule)](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- 학습에 쓰는 법: 관측 수·에피소드 길이·개체 수처럼 자라는 배열을 jit 할 때 형상 버킷으로 재컴파일을 몇 번으로 제한.
- 함정: 패딩된 특징 차원은 jnp.where(dimension_is_missing, 0, feat) 로 매 단계 다시 0 으로 — 안 하면 최적화가 가짜 차원을 움직임
- 함정: 패딩된 라벨은 PaddedArray 마스크로 GP 우도에서 제외해야 함

```
elif padding_type == PaddingType.MULTIPLES_OF_10: new_dims.append(int(math.ceil(dim / 10.0)) * 10)
elif padding_type == PaddingType.POWERS_OF_2:     new_dims.append(int(2 ** (math.ceil(math.log(dim, 2)))))
```

