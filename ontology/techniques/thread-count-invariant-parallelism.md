# 연산 순서를 고정해 스레드 수와 무관하게 비트 동일한 병렬 분해 (`thread-count-invariant-parallelism`)

- 분류: `cpu-parallel`
- 병목: `correctness-risk`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [docs/manual/structural/linear-solvers.md · PANEL / TILE are part of every entry's sequence of operations](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/structural/linear-solvers.md), [crates/solver/tests/speed.rs · timed (bits(r) equality across thread counts)](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/solver/tests/speed.rs)
- 학습에 쓰는 법: 병렬 환경 리셋·리덕션을 고정 순서로 해 워커 수를 바꿔도 학습 곡선이 비트 재현되게 한다.
- 함정: PANEL·TILE 처럼 연산 순서를 정하는 상수와, 일만 나누는 상수(BATCH_BYTES 등)를 구분해야 한다.

```
let found = bits(&r);
match &first {
    Some(expected) => assert!(*expected == found, "{name}: {count} threads give another result"),
    None => first = Some(found),
}
```

