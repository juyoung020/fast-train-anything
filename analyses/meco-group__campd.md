# meco-group/campd

## 개요
문맥(장애물) 조건부 확산모델로 Franka 팔 궤적을 생성(arXiv 2510.14615 동반 코드). YAML+레지스트리 구성, HF Accelerate, TorchJD 다목적, **CUDA 그래프 학습·추론**이 들어 있다. 학습 루프 고속화 관점에서 "CUDA 그래프를 PyTorch 학습 스텝에 안전하게 넣는 법"의 완성도 높은 참고 구현.

## 속도 주장
저장소엔 수치 없음.

## 기법
### 1. 학습 스텝 CUDA 그래프 (`cuda-graph-capture`)
- `src/campd/training/base.py` `_TrainCUDAGraphManager`
- 흐름: 워밍업 3회(사이드 스트림, 즉시 실행) → 캡처(fwd + scaled bwd만) → 이후 `copy_batch` 로 정적 버퍼에 복사 후 `replay`, 그래프 밖에서 unscale/clip/`optimizer.step`/`scaler.update`.
```python
with torch.cuda.graph(self._graph, stream=self._graph_stream):
    self.optimizer.zero_grad(set_to_none=True)
    losses_g, _, info_g = self.objective.step(self.model, batch)
    total_g.backward()
```
- 함정: `capturable=True`, 배치 고정(불완전 배치 건너뜀), DDP·TorchJD 불가, 스케줄러는 바깥이 관리.

### 2. 추론 루프 통째 캡처 (`whole-sampling-loop-graph`)
- `model.py` `sample`: 문맥 임베딩 + 모든 denoise 스텝 + hard conditioning 을 그래프 하나로. 워밍업 5회.

### 3. 부수 기법
- `fixed-capacity-buffers`: 장애물 종류별 최대 개수 패딩(`context_buffer_sizes`).
- `log-interval-host-sync`: `log_every_n_steps=10` 마다만 손실 `.item()`.
- `manual-gc-between-epochs`: `gc.disable()` 후 에폭 사이 `gc.collect()`.
- `batched-cfg-doubling`: CFG 조건/무조건을 배치 2배로 한 번에.
- `hoist-invariant-precompute`: 문맥 임베딩을 루프 밖에서 1회.
- `analytical-first-denoise-step`: 첫 스텝 망 평가 생략.
- `inference-step-count-reduction`: 추론 스케줄러·스텝 수 교체 가능.

## 검증·측정
- pytest 단위 테스트(CI), `FrankaTrajectoryValidator` 로 충돌·실현성 검증.
- 속도 측정 스크립트는 없음.

## 학습에 쓰는 법
PPO 업데이트가 작은 MLP 로 런치에 묶이면 그대로 이식: 정적 미니배치 버퍼 + fwd/bwd 캡처 + 바깥 step. 확산 정책을 롤아웃에 쓰면 샘플링 루프 통째 캡처.

## 출처
- https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py
- https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/models/diffusion/model.py
- https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/examples/franka/configs/spheres/inference.yaml
