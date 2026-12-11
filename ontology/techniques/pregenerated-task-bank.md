# 수백만 과제를 미리 생성해 압축 저장, 학습 때는 장치 배열 인덱싱으로 샘플 (`pregenerated-task-bank`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [dunnolab/xland-minigrid](../../analyses/dunnolab__xland-minigrid.md)

- 근거: [src/xminigrid/benchmarks.py · load_benchmark (load_bz2_pickle), Benchmark.sample_ruleset / get_ruleset](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/benchmarks.py)
- 학습에 쓰는 법: 리셋 때 비싼 과제·지형 생성을 하지 말고 미리 만든 은행에서 인덱스 샘플
- 함정: 과제 생성기(scripts/ruleset_generator.py)는 학습 밖에서 한 번만

```
def load_bz2_pickle(path):
    with bz2.open(path, "rb") as f: ruleset = pickle.load(f)
```

