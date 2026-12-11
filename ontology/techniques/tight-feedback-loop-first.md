# 고치기 전에 빠르고 결정적이며 실패를 잡을 수 있는 명령 하나부터 만들기 (`tight-feedback-loop-first`)

- 분류: `diagnose`
- 병목: `developer-time`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mattpocock/skills](../../analyses/mattpocock__skills.md)

- 근거: [skills/engineering/diagnosing-bugs/SKILL.md · Phase 1: Build a feedback loop](https://github.com/mattpocock/skills/blob/26fa27ad68141638ee4bc87a99b37dbca79a13da/skills/engineering/diagnosing-bugs/SKILL.md)
- 학습에 쓰는 법: 학습 고속화 작업도 먼저 '몇 초 안에 끝나는 고정 시드 스텝 벤치 + 정답 대조' 명령을 만든 뒤 최적화하고, 성능 회귀는 기준 측정 후 이분 탐색(git bisect run)으로 찾는다.
- 함정: 30초짜리 불안정한 루프는 없는 것과 비슷하다고 스킬 스스로 경고한다.

```
Can I make it faster? (Cache setup, skip unrelated init, narrow the test scope.)
Can I make it more deterministic? (Pin time, seed RNG, isolate filesystem, freeze network.)
Perf branch. ... establish a baseline measurement ... then bisect. Measure first, fix second.
```

