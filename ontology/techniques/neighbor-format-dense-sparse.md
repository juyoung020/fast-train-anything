# 이웃 리스트 형식을 Dense([N,max]) / Sparse(쌍 목록) / OrderedSparse(i<j 절반)로 선택 (`neighbor-format-dense-sparse`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- 근거: [jax_md/partition.py · NeighborListFormat](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py)
- 학습에 쓰는 법: 쌍 상호작용이 대칭이면 OrderedSparse 로 계산·메모리 절반
- 함정: Sparse 는 segment_sum 산포가 필요(가속기에서 원자 연산·정렬 비용)

