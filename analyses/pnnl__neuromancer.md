# pnnl/neuromancer

## 개요
학습형 최적화(L2O), 미분가능 예측제어(DPC), 신경 ODE/Koopman/SINDy 시스템 식별을 PyTorch 로 묶은 PNNL 프레임워크. relevance: core (MPC 를 학습 정책으로 대체 = 학습 루프 고속화).

## 속도 주장
없음.

## 기법
### 1. 리스트 append + 최종 stack (list-append-then-stack-rollout, 신규)
`src/neuromancer/system.py` `RolloutBuffers`:
> appending to a list is O(1), while concatenating onto a 3-d tensor reallocates and copies every step accumulated so far.
- 오프셋으로 기존 cat 방식과 읽기 의미 동일 유지.

### 2. DPC (differentiable-predictive-control, 신규)
정책 노드 + 모델 노드 롤아웃(`System.forward`) + `PenaltyLoss`.

### 3. 벌점/장벽 손실 (adaptive-penalty-update)
`loss.py` `PenaltyLoss`, `BarrierLoss`(log10·inverse·softexp 등).

### 4. 투영 보정 (gradient-projection-correction, 신규)
`modules/solvers.py` `GradientProjection`.

## 반면교사
- 매 스텝 torch.cat 누적(구 구현).

## 출처
- https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/system.py
- https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/loss.py
- https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/modules/solvers.py
