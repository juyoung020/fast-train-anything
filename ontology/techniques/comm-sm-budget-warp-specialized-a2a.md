# all-to-all 커널을 132 SM 중 20 SM(10 채널)만 쓰게 하고 워프 특화(IB 송신·IB→NVLink 전달·NVLink 수신 워프 수 동적 조정) (`comm-sm-budget-warp-specialized-a2a`)

- 분류: `communication-overlap`
- 병목: `communication`, `compute-bound`
- 사용 저장소: 1개

다른 이름: all-to-all 커널을 132 SM 중 20 SM(10 채널)만 쓰게 하고 워프 특화(IB 송신·IB→NVLink 전달·NVLink 수신 워프 수 동적 조정), 맞춤 PTX·청크 크기 튜닝으로 L2 사용 축소

## 사례

### [ref/deepseek](../../analyses/ref__deepseek.md)

- 근거: [https://arxiv.org/abs/2412.19437 · 3.2.2 Efficient Implementation of Cross-Node All-to-All](https://arxiv.org/abs/2412.19437)
- 효과: claim: 20 SM 으로 IB·NVLink 포화; source: https://arxiv.org/abs/2412.19437; conditions: H800
- 학습에 쓰는 법: 통신 커널이 계산 SM 을 얼마나 빼앗는지 예산을 정해 겹친다(DeepEP 로 공개).

