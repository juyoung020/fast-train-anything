# TensorAeroSpace/TensorAeroSpace

## 개요
F-16(종·횡 비선형, 손상 모델), B747/B737, 위성·로켓·쿼드로터 모델을 Gymnasium 환경으로 감싸고 PPO·SAC·DSAC·IHDP·ET-DHP·MPC 등 제어기를 모은 프레임워크. 학습 고속화 관점에서는 B747 선형 모델 torch 배치 환경과 비동기 체크포인트 저장이 재료이고, 나머지는 스칼라 NumPy 루프라 반면교사 성격. relevance: partial.

## 속도 주장
없음.

## 기법
### 1. torch 배치 선형 환경 (torch-batched-linear-env, 신규)
- `tensoraerospace/envs/b747_vec_torch.py` `ImprovedB747VecEnvTorch.step`
- 연속 (A,B) 를 `scipy.signal.cont2discrete` 로 한 번 이산화 → float32 torch 텐서로 device 상주 → `x @ Ad.T + u @ Bd.T` 로 N 개 동시 스텝. 레이트·크기 제한도 clamp 로 배치 처리, 보상 항들(오차·변화율·저크·진행 쉐이핑) 전부 텐서 연산.
- 함정: 리셋 경로의 `torch.where(done)`, `mask.sum().item()` 호스트 동기화.

### 2. 부분 리셋 (ic-pool-masked-reset)
- `_reset_done(done)`: 끝난 인덱스만 상태·카운터·기준신호 재설정.

### 3. 비동기 best 체크포인트 (async-checkpoint-writer, 신규)
- `agent/ppo/model.py` `_AsyncBestCheckpointSaver`: maxsize=1 큐 + 데몬 스레드. 새 작업이 오면 대기 중 작업을 버림. `_atomic_torch_save` 는 tmp→os.replace. 저장 실패는 경고로만(학습 중단 X).

### 4. Simulink 코드 생성 DLL (codegen-from-model)
- `aerospacemodel/simulinkModel/*/..._ert_shrlib_rtw/*.c` 와 win64 DLL 이 커밋됨. 파이썬 rtwtypes 로 호출.

### 5. 공력 테이블 1회 로드 (table-interp-search)
- `f16/nonlinear/angular/aero.py`: npz 테이블을 import 시 RegularGridInterpolator 로 고정. 그러나 질의는 스칼라마다 배열 생성.

## 검증·측정
- CI 품질 게이트: flake8≤30, ruff=0, mypy=0, bandit high=0 (`.github/ci-baselines.json`).

## 반면교사
- 비선형 모델 스칼라 보간 질의, 단일 인스턴스 NumPy 환경 → RL 대량 샘플링에 부적합.

## 출처
- https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/envs/b747_vec_torch.py
- https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/agent/ppo/model.py
- https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/f16/nonlinear/angular/aero.py
- https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/aerospacemodel/b747/nonlinear/_integrators.py
