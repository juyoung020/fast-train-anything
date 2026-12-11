# llnl/professor — 시뮬 앙상블 대리모델 학습·시각화 (relevance: partial)

## 개요
파라미터 [A,B,C,D]에서 시뮬레이션 필드 이미지(2D/3D float32)로 가는 PyTorch 대리모델을 학습한다(`prof-trainer`). 학습 방식은 MPI + DDP이고, 결과는 Dash GUI(`prof-vis`)로 실시간 탐색한다. 학습 루프(`src/professor/mltrainer.py`, 1,091줄)에 실측된 성능 노브가 많다.

## 속도 주장
| 항목 | 값 | 출처 |
|---|---|---|
| MI355X 1장, 파티션 없음(SPX) | 532 img/s | docs/mi355x_partition_modes.md |
| MI355X 1장, 8분할(CPX/NPS1) | 584 img/s (+9.8 %) | 같음 |
| SPX 4 GPU / 8 GPU | 2043 (3.86배) / 3797 img/s (7.17배) | 같음 |
| CPX 4 GPU(32 rank) | 1418 img/s (-31 %), 8 GPU(64 rank)는 RCCL segfault | 같음 |
조건: 512×512 fp32, `MIOPEN_FIND_MODE=2` + `PROF_DROP_LAST=1` + `--compile`.

## 기법
1. **호스트 동기화 제거** (`no-host-sync`): 스텝마다 하던 `.item()`을 없앴다. l1·l2 합은 `+=`로, linf는 `torch.maximum`으로 장치 텐서에 누적하고 에폭이 끝날 때 한 번만 읽는다. 주석이 "합은 스텝별 합과 똑같다"고 보증한다.
   ```python
   train_loss_gpu += losses["l1-sum"]
   train_l8_gpu = torch.maximum(train_l8_gpu, losses["linf"])
   ...
   train_loss = train_loss_gpu.item()   # 에폭당 1회
   ```
   학습에 쓰는 법: RL 리턴이나 손실 로그를 장치에 누적하고 로그 주기에만 읽는다.
2. **기울기 누적 + DDP `no_sync`** (`ddp-no-sync-grad-accumulation`): 누적 중간 마이크로배치에서는 all-reduce를 하지 않는다. 에폭 끝의 자투리 그룹은 실제 그룹 크기로 나눠 평균을 맞춘다.
3. **ZeroRedundancyOptimizer**: Adam 상태를 rank마다 나눠 들고 있어 메모리를 줄인다. `PROF_PLAIN_ADAM=1`이면 일반 Adam으로 돌아간다.
4. **bf16 autocast, fp16 금지**: bf16은 지수 범위가 FP32와 같아 grad scaler가 필요 없다. 그래서 fp16을 넣으면 `ValueError`를 낸다. 함정: forward-mode JVP는 autocast를 건너뛰므로 그 구간은 명시적으로 fp32로 돌린다.
5. **channels_last + cudnn.benchmark**: 환경변수 토글이다. 모델과 입력·타깃을 모두 같은 형식으로 바꾼다.
6. **DataLoader 설정**: `forkserver`를 쓸 수 있으면 쓰고 아니면 `spawn`을 쓴다. `prefetch_factor=1`. 또 `torch.cuda.init()`을 MPI init 뒤, 모듈 import가 아니라 main 안에서 부른다. 워커가 모듈을 다시 import하기 때문이다.
7. **torch.profiler + record_function**: `epoch_setup`, `optimizer_step`, `other_losses` 구간으로 나눠 프로파일한다. 메모리 프로파일도 선택할 수 있다.
8. **Sobolev 손실** (`sobolev-jvp-loss`): 데이터에 들어 있는 민감도(∂필드/∂입력)를 무작위 방향 하나의 JVP로 맞춘다. 전체 Jacobian을 만들지 않고 순전파 JVP 1회로 끝난다.
9. **파티션 모드 실측**: 작은 모델이면 GPU 하나를 쪼개 여러 rank로 채우는 편이 +10 %다. 반대로 다중 GPU DDP에서는 rank 수가 늘어 all-reduce 비용이 더 커진다.

## 검증·측정
- `tests/unit`(스케일링, LR 스케줄, Sobolev), `tests/mltrainer-integration`(재시작, LR 스케줄, 실제 학습). 작은 체크포인트를 함께 둔다.
- 파티션 비교는 파티션마다 들어가는 최대 배치를 쓰고, 같은 GPU 수끼리 비교한다.

## 반면교사
- 문서 스스로 경고한다: 데이터셋이 작아 rank당 스텝이 약 4개뿐이면 확장 효율이 실제보다 나쁘게 나온다(강한 확장의 착시).
- `mpi.py::load_balance_inds`는 rank 배정을 파이썬 루프로 한다. 사소하지만 벡터화할 수 있다.

## 출처
- https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py
- https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/docs/mi355x_partition_modes.md
- https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mpi.py
