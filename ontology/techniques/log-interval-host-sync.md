# GPU 손실 읽기(.item 동기화)를 N 스텝마다만 (`log-interval-host-sync`)

- 분류: `launch-sync`
- 병목: `host-sync`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/training/base.py · CUDAGraphCfg.log_every_n_steps / _TrainCUDAGraphManager.read_losses](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- 학습에 쓰는 법: PPO/지도학습 루프에서 손실 로그를 매 스텝 .item() 하지 말고 N 스텝마다 읽어 CPU-GPU 동기화를 줄인다.

```
# How often to read losses from GPU (causes a CUDA sync).
# Lower values give more frequent logging but reduce throughput.
log_every_n_steps: int = 10
```

