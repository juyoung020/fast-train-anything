# 포드 내 12-way 모델 x 256-way FSDP, 포드 간 2-way DP; 호스트 1:1 기울기 전송을 작은 청크·다중 흐름으로 쪼개 DCN 혼잡 완화 (`pod-level-dp-chunked-dcn-flows`)

- 분류: `communication-overlap`
- 병목: `communication`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2204.02311 · Section 4 Training Infrastructure](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2204.02311)
- 효과: claim: 1.3 GB per host pair per step, 81 Tbps aggregate burst, MFU 46.2% / HFU 57.8%; source: https://arxiv.org/abs/2204.02311; conditions: 6144 TPU v4, 1536 hosts, 2 pods
- 학습에 쓰는 법: 노드 간 링크가 느릴 때 기울기 전송 분산

