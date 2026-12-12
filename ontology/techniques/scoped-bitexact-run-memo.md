# 한 편집 해법 범위 안에서만 LM 실행을 읽는 모든 입력(스케치·배치·값·시작점 비트·반복 상한)의 해시로 기억 (`scoped-bitexact-run-memo`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 한 편집 해법 범위 안에서만 LM 실행을 읽는 모든 입력(스케치·배치·값·시작점 비트·반복 상한)의 해시로 기억, 최대 512 개, 범위 끝(패닉 포함)에 전부 잊음

## 사례

### [tangency-labs/solidcraft](../../analyses/tangency-labs__solidcraft.md)

- 근거: [crates/sketch/src/lm_memo.rs · scope / MEMO / MAX_ENTRIES](https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/crates/sketch/src/lm_memo.rs)
- 효과: claim: 반복된 하위 실행이 실패 편집 시간의 대부분이었음 — 메모로 제거; source: crates/sketch/src/lm_memo.rs; conditions: 연속법 폴백이 일어나는 큰 스케치
- 학습에 쓰는 법: 단계 수를 늘려 다시 시도하는 연속법·커리큘럼 재시도는 앞선 시도의 하위 실행을 똑같이 반복한다 — 범위 한정 비트 키 메모로 지운다.
- 함정: 키에 시작점을 비트 단위로 넣어야 결과가 정확히 같음
- 함정: thread_local + Drop 가드로 범위 밖 누수·패닉 후 오염 방지

```
//! stepped there by continuation, and when that fails, by [`super::solve_in_steps`] in 2, 4, 8
//! and 16 steps: each try starts from the same stored state, and its first sub-steps are runs the
//! tries before it already made, on the same values from the same start. On a sketch whose edit
//! fails that way, those repeats were most of the time
```

