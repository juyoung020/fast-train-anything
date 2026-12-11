# 성능 회귀 테스트 = 감싼 기준 알고리즘보다 큰 여유로 더 좋아야 통과 (`beat-baseline-perf-test`)

- 분류: `verification`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- 근거: [tests/test_performance.py · module docstring](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/tests/test_performance.py)
- 학습에 쓰는 법: 학습 고속화 변경은 '기준 대비 승률/점수가 큰 여유로 나음' 부등식으로 CI 에 고정, 정확한 수치는 느슨한 golden 으로 드리프트만 추적.
- 함정: slow 마크 — 편집마다 돌리는 게이트에서는 빼고 배포 전 전체 테스트에서만

```
* Assertions on a large-margin inequality (SAO score < half the baseline's). An inequality with
  a wide margin is robust across platforms/BLAS, unlike a committed float value.
* Golden snapshots of the exact seed-1 scores for drift tracking (loose tolerance)
```

