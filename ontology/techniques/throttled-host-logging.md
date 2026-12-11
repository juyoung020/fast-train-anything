# 이력·로그·체크포인트·결과 파일 쓰기를 log_every/output_every/serialise_every 로 띄엄띄엄 — 그 외 스텝은 손실을 호스트로 안 가져옴 (`throttled-host-logging`)

- 분류: `postprocessing-reduction`
- 병목: `host-sync`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: GPU 손실 읽기(.item 동기화)를 N 스텝마다만 / 이력·로그·체크포인트·결과 파일 쓰기를 log_every/output_every/serialise_every 로 띄엄띄엄 — 그 외 스텝은 손실을 호스트로 안 가져옴

## 사례

### [meco-group/campd](../../analyses/meco-group__campd.md)

- 근거: [src/campd/training/base.py · CUDAGraphCfg.log_every_n_steps / _TrainCUDAGraphManager.read_losses](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- 학습에 쓰는 법: PPO/지도학습 루프에서 손실 로그를 매 스텝 .item() 하지 말고 N 스텝마다 읽어 CPU-GPU 동기화를 줄인다.

```
# How often to read losses from GPU (causes a CUDA sync).
# Lower values give more frequent logging but reduce throughput.
log_every_n_steps: int = 10
```

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- 근거: [pancax/trainer.py · Trainer.__init__ (log_every=1000, output_every=10000, serialise_every=10000) / Trainer.step](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/trainer.py), [pancax/history_writer.py · HistoryWriter.write_history (if epoch % self.log_every == 0)](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/history_writer.py)
- 학습에 쓰는 법: 학습 루프 로깅·저장은 N 스텝마다만 하고, 나머지 스텝은 장치 배열을 건드리지 않아 비동기 디스패치가 이어지게 한다.
- 함정: Trainer.step 은 매 스텝 write_history 를 호출 — 조건 검사만 하므로 손실 배열이 장치에 남지만, 조건문 안에서 float 변환 시 그 스텝은 동기화

