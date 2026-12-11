# 계획 시간이 예산을 넘으면 더 가벼운 후보 수 프로필로 내리고, 예산 45 % 미만이면 다시 올리는 적응형 MPC 부하 조절 (`compute-budget-profile-ladder`)

- 분류: `convergence-control`
- 병목: `tail-latency`
- 사용 저장소: 1개

## 사례

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [controllers/mpc/release/src/mpc/planner.py · MPCPlanner._adapt_profile](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/controllers/mpc/release/src/mpc/planner.py)
- 학습에 쓰는 법: 고정 제어 주기(예 16.67 ms) 안에 넣어야 하는 온라인 계획·탐색은 측정 시간으로 샘플 수를 자동 조절한다.
- 함정: 올림·내림 문턱을 비대칭(100 %·45 %)으로 두어 진동 방지

```
budget = self.config.compute_budget_ms
if elapsed_ms > budget and self._profile_index < len(self._profiles) - 1:
    self._profile_index += 1
elif elapsed_ms < 0.45 * budget and self._profile_index > 0:
    self._profile_index -= 1
```

