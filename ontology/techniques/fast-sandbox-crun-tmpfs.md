# 코드 보상 샌드박스를 crun·미리 만든 cgroup·tmpfs 오버레이로 기동 0.04s (`fast-sandbox-crun-tmpfs`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [ref/moonshot](../../analyses/ref__moonshot.md)

- 근거: [https://arxiv.org/abs/2501.12599 · Code Sandbox](https://github.com/ref/moonshot/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2501.12599)
- 효과: claim: 기동 0.12→0.04s, 초당 컨테이너 27→120(16코어); source: https://arxiv.org/abs/2501.12599; conditions: Docker 대비
- 학습에 쓰는 법: 코드 RL 보상 계산이 롤아웃을 막지 않게.

