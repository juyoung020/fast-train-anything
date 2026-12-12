# 새로 합류한 추론 인스턴스는 기존 인스턴스 CPU 에서 RDMA P2P(Mooncake transfer engine)로 가중치 수신 (`p2p-weight-transfer-elastic-join`)

- 분류: `communication-overlap`
- 병목: `load-imbalance`, `network-bandwidth`
- 사용 저장소: 1개

다른 이름: 새로 합류한 추론 인스턴스는 기존 인스턴스 CPU 에서 RDMA P2P(Mooncake transfer engine)로 가중치 수신, 송수신 쌍별 버킷 배정 최적화

## 사례

### [MoonshotAI/checkpoint-engine](../../analyses/MoonshotAI__checkpoint-engine.md)

- 근거: [checkpoint_engine/p2p_store.py · P2PStore](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/p2p_store.py), [README.md · Optimized P2P Bucket Assignment](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/README.md)
- 효과: claim: Kimi-K2 FP8 16 GPU 갱신 17.49s(broadcast 14.36s); source: README.md; conditions: 16xH20 TP16
- 학습에 쓰는 법: 장애 재시작·탄력 확장된 롤아웃 인스턴스를 서비스 중인 인스턴스에 영향 없이 따라잡게 한다.
- 함정: XPU 는 P2P 미지원

