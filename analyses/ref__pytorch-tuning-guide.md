# 참고 문서: PyTorch Performance Tuning Guide

출처: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html

## 요점
- 데이터 로딩(전처리 줄이기): `num_workers > 0`, `pin_memory=True`(GPU 복사 비동기화).
- 학습 루프:
  - 평가 때 `no_grad`, BN 앞 conv의 bias 끄기.
  - `zero_grad(set_to_none=True)` 로 memset을 없앤다.
  - torch.compile로 점별 연산을 융합하고, channels_last를 쓴다.
  - 체크포인팅, 디버그 API(anomaly detection, profiler) 끄기.
- CPU: numactl로 소켓 고정, `OMP_NUM_THREADS`·`OMP_PROC_BIND`·`OMP_SCHEDULE`, `KMP_BLOCKTIME`, jemalloc/tcmalloc. 과다 스레드를 막는다.
- GPU:
  - `torch.set_float32_matmul_precision`(TF32), CUDA Graphs("reduce-overhead"), `cudnn.benchmark=True`.
  - `.item()`·`print`·`.cpu()` 같은 동기화를 피하고, 텐서는 디바이스에서 바로 만든다.
  - AMP는 최대 3배, 차원은 8의 배수, 가변 길이는 최대 길이 배치로 메모리를 미리 할당한다.
- 분산: DataParallel 대신 DDP, 누적 중 `no_sync`, `find_unused_parameters` 쓰지 않기·층 순서 맞추기, 시퀀스 길이별 버킷으로 부하를 균형 맞춘다.

## 연결된 기법
- no-host-sync, ddp-no-sync-grad-accumulation, pinned-host-staging, bf16-autocast-no-scaler → stanford-cs336__assignment2-systems.yaml
