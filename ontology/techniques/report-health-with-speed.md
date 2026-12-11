# 빨라진 run 은 NaN 없음·overflow 없음·정확도 허용오차를 먼저 확인 (`report-health-with-speed`)

- 분류: `measurement`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 3개

다른 이름: RTF와 비행 품질(APE, 도달 수, 기울기 코사인)을 같은 레코드에 기록 / 벤치마크마다 결과 유한성 검사(jax_debug_nans 가 jit 반복 호출을 안 보므로 명시 검사) / 빨라진 run 은 NaN 없음·overflow 없음·정확도 허용오차를 먼저 확인

## 사례

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [docs/data/examples_bench.json · rtf[pid], ape_trans_rmse_m[pid], gradient_cosine[gain_tuning]](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/data/examples_bench.json)
- 학습에 쓰는 법: 속도 숫자 옆에 정확도 지표를 항상 같이 남긴다

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Time the workload](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 속도 보고에 발산·overflow 카운트를 함께 출력.

```
A run that blows up or drops contacts can look faster because it is doing less work.
```

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- 근거: [probdiffeq/util/benchmark_util.py · assert_finite](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/benchmark_util.py)
- 학습에 쓰는 법: 빠른 설정이 NaN 을 내면 속도 기록을 무효화

```
# This check is explicit because 'jax_debug_nans' does not
# inspect repeated calls of a jitted function.
```

