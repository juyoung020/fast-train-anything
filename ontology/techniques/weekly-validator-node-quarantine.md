# 주간 자동 검증기(메모리 테스트, GEMM 스트레스, 노드 내 allreduce 대역)로 불량 노드를 스케줄에서 제외 + 5분 주기 체크포인트 (`weekly-validator-node-quarantine`)

- 분류: `verification`
- 병목: `correctness-risk`, `straggler`
- 사용 저장소: 1개

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2408.14158 · Reliability strategies](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2408.14158)
- 효과: claim: Xid 74(NVLink) 가 Xid 오류의 42.57%; source: https://arxiv.org/abs/2408.14158; conditions: 1년 운영
- 학습에 쓰는 법: 느린·고장 장치가 전체를 끄는 것을 사전 검사로 차단.

