# 오프폴리시(SAC/TQC)에서 경험 수집과 기울기 갱신을 두 스레드로 동시 진행 (`parallel-collect-train-threads`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- 근거: [rl_zoo3/callbacks.py · ParallelTrainCallback](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/callbacks.py)
- 학습에 쓰는 법: 실로봇·느린 시뮬 오프폴리시 학습에서 수집과 갱신을 겹쳐 벽시계 시간을 줄인다.
- 함정: 모델 사본을 파일 저장/로드로 만들고 train/save 를 몽키패치 — 정책이 몇 롤아웃 늦음(오프폴리시라 허용)
- 함정: sleep_time 으로 수집 fps 를 제한해 학습과 비율 조절

```
def train(self) -> None:
    self._model_ready = False
    self.process = Thread(target=self._train_thread, daemon=True)
    self.process.start()
```

