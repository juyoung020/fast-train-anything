# diff→ne(0)→cum_sum 식 하나로 구간(이벤트) 번호 부여 (`vectorized-segment-id`)

- 분류: `vectorization`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/PyProBE](../../analyses/ImperialCollegeLondon__PyProBE.md)

- 근거: [pyprobe/cyclers/basecycler.py · BaseCycler.event_expr](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/cyclers/basecycler.py)
- 학습에 쓰는 법: 긴 궤적 로그를 에피소드·단계 경계로 나눌 때 파이썬 루프 대신 누적합 식으로 번호를 매긴다.

```
pl.col("Step").diff().fill_null(0).ne(0).cum_sum().cast(pl.UInt64).alias("Event")
```

