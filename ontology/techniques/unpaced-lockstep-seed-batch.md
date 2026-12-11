# 몬테카를로는 페이싱 끄고(--rtf 0) 락스텝으로 돌려 결과를 시드만의 함수로, 시드 하나로 센서·난류 전부 파생 (`unpaced-lockstep-seed-batch`)

- 분류: `verification`
- 병목: `correctness-risk`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- 근거: [scripts/run_navigation_batch.py · fly ("--rtf", "0", --turbulence-seed N)](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/scripts/run_navigation_batch.py), [.github/workflows/step10-monte-carlo.yml · seeds_per_job matrix](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/.github/workflows/step10-monte-carlo.yml)
- 학습에 쓰는 법: 평가 배치는 벽시계 페이싱을 끄고 결정론 시드로 — 재현성과 속도 동시 확보. 고정 포트·전역 이름 같은 자원은 병렬화를 막으니 인스턴스별로 분리.
- 함정: GPS FMU 의 고정 UDP 포트·공유메모리 이름 충돌로 한 호스트에서 병렬 실행 불가 → 잡 단위로만 병렬.

