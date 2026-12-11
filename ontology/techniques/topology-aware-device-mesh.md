# 모델 병렬 타일(x,y,z,core)을 물리 토폴로지 인수로 잡고 같은 노드 코어부터 채움, 호스트 연속성 유지 (`topology-aware-device-mesh`)

- 분류: `multi-device`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [google-research/t5x](../../analyses/google-research__t5x.md)

- 근거: [t5x/partitioning.py · get_mesh (model_parallel_submesh, tile_by_host_if_needed)](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/partitioning.py)
- 학습에 쓰는 법: TP 그룹을 가장 빠른 링크(같은 칩/노드) 안에 둔다

```
# if you need a tile of more than 1 core, then you should first increase `core`:
# e.g., for TPU v3, (1,1,1,2) is better than (2,1,1,1).
```

