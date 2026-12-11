# coarse→medium→fine 자동 재실행, 인접 Cd 차이 2% 이내면 더 거친 격자를 신뢰 (`mesh-independence-sweep`)

- 분류: `measurement`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OwenTWebb/slipstream](../../analyses/OwenTWebb__slipstream.md)

- 근거: [backend/app/mesh.py · next_step (DEFAULT_TOL_PCT = 2.0)](https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/mesh.py)
- 학습에 쓰는 법: 대리모델 학습 데이터 생성 시 해상도를 정확도 허용오차 기준으로 고르면 가장 싼 충분한 해상도에서 데이터를 만든다

