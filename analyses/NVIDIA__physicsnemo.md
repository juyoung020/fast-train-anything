# NVIDIA/physicsnemo — 물리 AI 학습 프레임워크

## 개요
FNO, MeshGraphNet, Transolver, DoMINO, GraphCast 류 모델과 데이터파이프. 시뮬 고속화와 겹치는 부분은 GPU 데이터 생성, 학습 스텝 CUDA graph, I/O 펌프.

## 속도 주장
저장소 코드에서 수치 없음.

## 기법
1. **GPU 즉석 데이터 생성** (`datapipes/benchmarks/darcy.py`): Warp 커널로 랜덤 투수율 생성 → 다격자 적흑 SOR → 배치 텐서. 수렴 검사는 `iterations_per_convergence_check`회마다 `inf_residual.numpy()`.
2. **적흑 다격자 SOR**: 색 0/1 커널 번갈아 제자리 갱신, `omega = min(2/(1+sin(pi/(n+1))), max)`.
3. **StaticCaptureTraining** (`utils/capture.py`): 11회 워밍업은 사이드 스트림에서, 12번째에 forward+AMP를 `torch.cuda.graph`로 녹화, 이후 replay. DDP면 barrier + 10초 지연(우회). `zero_grad(set_to_none=True)`.
4. **IOPump** (`datapipes/io_pump.py`): 디스패처 스레드 + 세마포어 depth 배압 + FIFO 큐 + 예외 전파. dispatch_fn은 커널 launch 금지.

## 학습에 쓰는 법
대리모델 학습: 데이터 시뮬을 같은 GPU에서 돌려 I/O 제거, 스텝은 CUDA graph, 디스크 데이터는 배압 펌프.

## 출처
- https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/benchmarks/darcy.py
- https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/utils/capture.py
- https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/io_pump.py
