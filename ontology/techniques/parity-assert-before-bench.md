# 속도 비교 전 컴파일판·GPU판이 일반판과 출력·기울기가 같은지 assert (`parity-assert-before-bench`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 벤치마크 전에 새 구현과 참조 구현의 결과가 같은지 assert / 속도 비교 전 컴파일판·GPU판이 일반판과 출력·기울기가 같은지 assert

## 사례

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- 근거: [archive/ultrastick/cluster/bench_compile.sbatch · === 1. compiled step = plain step](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_compile.sbatch), [archive/ultrastick/cluster/bench_device.sbatch · === 1. GPU = CPU](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_device.sbatch)
- 학습에 쓰는 법: torch.compile·GPU 이전·커널 교체 전에 출력과 기울기를 같은 입력으로 대조하고 통과해야만 속도를 잰다.
- 함정: GPU 는 합성곱 TF32 반올림으로 상대 1e-2 까지 허용

```
dy = (out["plain"][0] - out["compiled"][0]).abs().max().item()
dg = (out["plain"][1] - out["compiled"][1]).abs().max().item()
assert dy < 1e-4 and dg < 1e-3, "compiled step differs from the plain step"
```

### [toeverything/AFFiNE](../../analyses/toeverything__AFFiNE.md)

- 근거: [packages/backend/native/benchmark/index.js · assert.strictEqual(encoding_for_model('gpt-4o')...count(FIXTURE))](https://github.com/toeverything/AFFiNE/blob/6de1c7336e00f563cd35607ba5f213035ed6bda2/packages/backend/native/benchmark/index.js)
- 학습에 쓰는 법: 포팅한 보상·관측 커널을 벤치할 때 같은 입력에서 원본과 결과 일치를 먼저 assert 하고 나서 시간을 잰다.

```
assert.strictEqual(
  encoding_for_model('gpt-4o').encode_ordinary(FIXTURE).length,
  fromModelName('gpt-4o').count(FIXTURE)
);
bench.add('tiktoken', ...).add('native', ...)
```

