# 90 개 부품을 해석해(69)·독립 커널 FreeCAD(21)와 부피·면적·무게중심·bbox(상대 1e-3)·Hausdorff 거리로 대조 (`independent-oracle-tests`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [tangency-labs/solidcraft](../../analyses/tangency-labs__solidcraft.md)

- 근거: [docs/oracle.md · cargo xtask oracle](https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/docs/oracle.md)
- 학습에 쓰는 법: 시뮬 포팅 검증 기준을 자기 구현이 아닌 해석해·독립 구현에서 가져온다.
- 함정: 기준값을 고치면 이전 통과 기록은 다시 돌려야 유효(문서에 명시)

