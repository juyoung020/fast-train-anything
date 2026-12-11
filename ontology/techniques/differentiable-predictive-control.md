# 제약 MPC 를 정책망 + 미분가능 모델 롤아웃 + 벌점 손실로 오프라인 학습(DPC) (`differentiable-predictive-control`)

- 분류: `model-reduction`
- 병목: `tail-latency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [pnnl/neuromancer](../../analyses/pnnl__neuromancer.md)

- 근거: [src/neuromancer/system.py · System.forward](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/system.py), [src/neuromancer/loss.py · PenaltyLoss](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/loss.py)
- 학습에 쓰는 법: 온라인 MPC 풀이를 학습된 정책 한 번 추론으로 대체해 실시간·대량 롤아웃 비용을 줄인다.
- 함정: 제약은 벌점이라 하드 보장 없음 - 투영(GradientProjection) 또는 안전 필터 병행

