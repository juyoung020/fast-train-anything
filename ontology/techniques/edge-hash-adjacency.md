# 정점 쌍 해시(KA·a+KB·b)로 인접 관계 O(N) 구성 (`edge-hash-adjacency`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- 근거: [src/common/hash.c · MMG5_mmgHashTria](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/hash.c)
- 학습에 쓰는 법: 접촉쌍·이웃쌍 중복 제거에 정렬 대신 해시
- 함정: 충돌 체인 공간이 모자라면 재할당(hash->max) — 초기 크기 추정 중요

```
key = (MMG5_KA*(int64_t)ia + MMG5_KB*(int64_t)ib) % hash->siz;
```

