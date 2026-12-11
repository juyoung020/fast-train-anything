# NCCL 통신 그룹 초기화를 TCPStore→Redis, 그룹 생성 순서 변경으로 장벽 O(n²)→O(n) (`fast-collective-init-redis`)

- 분류: `launch-sync`
- 병목: `developer-time`, `host-sync`
- 사용 저장소: 1개

## 사례

### [ref/bytedance](../../analyses/ref__bytedance.md)

- 근거: [https://arxiv.org/abs/2402.15627 · Fast initialization](https://github.com/ref/bytedance/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2402.15627)
- 효과: claim: 2,048 GPU 1047s→5s 미만, 1만+ GPU 30s 미만; source: https://arxiv.org/abs/2402.15627; conditions: ''
- 학습에 쓰는 법: 잦은 재시작 시 초기화 비용 제거.

