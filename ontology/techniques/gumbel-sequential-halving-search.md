# 루트에서 Gumbel-top-k 후보를 뽑고 sequential halving 으로 시뮬레이션 배분 → 시뮬레이션 수가 적어도 정책 개선 (`gumbel-sequential-halving-search`)

- 분류: `algo-selection`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mctx](../../analyses/google-deepmind__mctx.md)

- 근거: [mctx/_src/policies.py · gumbel_muzero_policy](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/policies.py), [mctx/_src/seq_halving.py · score_considered](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/seq_halving.py)
- 학습에 쓰는 법: 시뮬레이션 예산을 크게 줄인 탐색 학습

