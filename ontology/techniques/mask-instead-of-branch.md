# 비용 판정을 분기 대신 torch.where 마스크로 (`mask-instead-of-branch`)

- 분류: `divergence`
- 병목: `branch-divergence`, `python-overhead`
- 사용 저장소: 2개

다른 이름: Metropolis 수락/거절을 마스크로 / 비용 판정을 분기 대신 torch.where 마스크로

## 사례

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- 근거: [safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py · compute_cost](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py)
- 학습에 쓰는 법: 배치 환경 조건부 신호는 where 로

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/mcmc/vector_mcmc.py · VectorMCMC._perform_mcmc_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py)
- 학습에 쓰는 법: 개체별 분기(리셋·수락)를 where 로 바꿔 배치 전체를 같은 경로로 진행

