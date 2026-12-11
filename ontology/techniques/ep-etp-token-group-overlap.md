# MoE 에 ETP·EDP 그룹을 따로 두고 토큰 그룹 단위로 all-to-all 과 전문가 계산을 겹침 (`ep-etp-token-group-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개

## 사례

### [ref/minimax](../../analyses/ref__minimax.md)

- 근거: [https://arxiv.org/abs/2501.08313 · EP-ETP overlap](https://github.com/ref/minimax/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2501.08313)
- 효과: claim: 순수 MoE 통신 부담 50% 감소; source: https://arxiv.org/abs/2501.08313; conditions: 1,500~2,500 H800
- 학습에 쓰는 법: MoE 학습 통신 숨김.

