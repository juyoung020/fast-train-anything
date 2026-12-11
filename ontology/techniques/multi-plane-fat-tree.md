# GPU-NIC 쌍마다 독립 네트워크 평면을 둔 2층 팻트리(MPFT)로 3층 대비 저비용 확장 (`multi-plane-fat-tree`)

- 분류: `multi-device`
- 병목: `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2505.09343 · Multi-Plane Fat-Tree](https://github.com/ref/deepseek/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2505.09343)
- 효과: claim: 엔드포인트당 $4.39k vs FT3 $7.5k, 최대 16,384 GPU; source: https://arxiv.org/abs/2505.09343; conditions: 이론
- 학습에 쓰는 법: 클러스터 설계 참고(직접 구현 대상 아님).

