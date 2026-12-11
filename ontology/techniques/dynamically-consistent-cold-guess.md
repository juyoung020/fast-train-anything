# 냉시작 추정은 직선 보간보다 '제자리 정지'(동역학적으로 일관된) 궤적 (`dynamically-consistent-cold-guess`)

- 분류: `warm-start-continuation`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- 근거: [alvik_mpc_tutorial/mpc.py · MPCSolver._reset_guess](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py)
- 효과: claim: 직선 추정은 장애물 근처에서 0회 반복 실패, 정지 추정은 13–49회로 수렴; source: alvik_mpc_tutorial/mpc.py; conditions: Alvik 로봇, N=100, fatrop tol 1e-3
- 학습에 쓰는 법: 리셋 직후 MPC/궤적 최적화 초기값으로 '현재 상태 유지' 궤적을 써서 첫 풀이 실패를 줄인다.
- 함정: 목표 방향 직선 추정은 동역학 연결 제약을 크게 위반해 내부점이 첫 단계에서 실패

```
A straight-line-to-goal guess was tried and measured WORSE near an obstacle's
keep-out (0-iteration failures vs. 13-49 for the stationary guess) -- a dynamically
inconsistent trajectory is a worse starting point than simply not moving.
```

