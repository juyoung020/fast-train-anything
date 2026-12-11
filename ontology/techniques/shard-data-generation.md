# 비행 데이터 생성을 --shard i --n-shards N 으로 배열 작업 분할 (`shard-data-generation`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- 근거: [scripts/generate_flights.py · --shard / --n-shards](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/generate_flights.py), [cluster/gen_data.sbatch · sbatch array](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/cluster/gen_data.sbatch)
- 학습에 쓰는 법: 오프라인 데이터셋(전문가 궤적·시뮬 비행)은 샤드 단위 독립 작업으로 나눠 클러스터 배열 잡으로 생성한다.

