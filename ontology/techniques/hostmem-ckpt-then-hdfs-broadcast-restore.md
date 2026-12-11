# 체크포인트를 호스트 메모리로 수 초에 덤프 후 HDFS 로 비동기, 복구는 DP 그룹당 한 워커만 읽고 broadcast (`hostmem-ckpt-then-hdfs-broadcast-restore`)

- 분류: `data-pipeline`
- 병목: `host-sync`, `network-bandwidth`
- 사용 저장소: 1개

## 사례

### [ref/bytedance](../../analyses/ref__bytedance.md)

- 근거: [https://arxiv.org/abs/2402.15627 · Fault tolerance](https://github.com/ref/bytedance/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2402.15627)
- 효과: claim: 15분 내 진행 회복, 유효 학습 시간 90% 이상, 장애 90% 이상 자동 처리; source: https://arxiv.org/abs/2402.15627; conditions: 수 주, 100회 이상 재시작
- 학습에 쓰는 법: 대규모 학습 goodput.

