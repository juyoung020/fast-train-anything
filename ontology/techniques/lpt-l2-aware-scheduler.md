# 인과 어텐션 타일을 가장 긴 작업 우선(LPT)으로 배정하되 K·V 가 L2(32MB)에 들어가는 구역 단위로 스위즐 (`lpt-l2-aware-scheduler`)

- 분류: `scheduling-batching`
- 병목: `cache-miss`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/tile_scheduler.hpp · DynamicPersistentTileScheduler (size_l2, swizzle)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/tile_scheduler.hpp)
- 학습에 쓰는 법: 작업 길이가 다른 타일(인과 마스크, 가변 길이 에피소드)은 긴 것부터 지속 블록에 배정
- 함정: 스위즐 구역은 2의 거듭제곱이 더 빠름(주석), 나머지 헤드 수 처리 별도

```
// longest-processing-time-first scheduling: the longest remaining tile is assigned to the first SM that's free.
int const size_l2 = 32 * 1024 * 1024;  // 32 MB for K & V
int const swizzle = (size_l2 < size_one_kv_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_kv_head))) * ...;
```

