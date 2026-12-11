# 의사난수 순열(_prp, Feistel류)로 인덱스→샘플을 계산해 셔플 버퍼 없이 결정적·즉시 재개 가능한 랜덤 접근 (`deterministic-shuffle-permutation`)

- 분류: `data-pipeline`
- 병목: `correctness-risk`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- 근거: [src/levanter/data/_prp.py · Permutation](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/data/_prp.py), [src/levanter/data/permutation.py · PermutationDataset / EraShufflingDataset](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/data/permutation.py)
- 학습에 쓰는 법: 재개 시 데이터 위치 복원이 O(1) — 셔플 상태를 저장할 필요 없음.

