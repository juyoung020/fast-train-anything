# 작업 분할 상수를 실측으로 정하고 근거(기계·모델·차이%)를 문서에 남김 (`measured-tuning-constants`)

- 분류: `measurement`
- 병목: `load-imbalance`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [docs/manual/structural/linear-solvers.md · BATCH_BYTES / PACKED_KEPT / PARALLEL_ENTRIES / SORTED](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md)
- 효과: claim: 8 MB 배치 7–15 % 단축, 32 MB 추가 3–9 %; source: docs/manual/structural/linear-solvers.md; conditions: 57k–918k 미지수 8개 모델, i7-13700KF 24 스레드
- 학습에 쓰는 법: 배치 크기·청크 크기 같은 상수는 여러 문제 크기에서 스윕하고 잡음 범위와 함께 근거를 남긴다.
- 함정: 두 실행 사이 차이(1 %) 안의 값은 같다고 보고 중간값을 고른다.
- 함정: 1 스레드에서는 배치가 오히려 느려(7.31 s vs 6.79 s) 배치를 끈다.

```
BATCH_BYTES: ... Against one update at a time, batches of 8 MB take 7 to 15 % less time;
32 MB takes 3 to 9 % less than 8 MB; 128 MB takes from 1 % more to 7 % less than 32 MB.
```

