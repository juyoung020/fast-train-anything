# 지표를 GPU 텐서로 쌓아 두고 metrics_collect_interval(기본 5)마다 한꺼번에 CPU로 옮겨 별도 CPU 프로세스 그룹 + 스레드풀에서 비동기 all-reduce·로깅 (`async-metrics-bookkeeping`)

- 분류: `postprocessing-reduction`
- 병목: `gpu-idle`, `host-sync`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: jit 안 학습 지표를 io_callback 으로 호스트 텐서보드에 기록 / 지표를 GPU 텐서로 쌓아 두고 metrics_collect_interval(기본 5)마다 한꺼번에 CPU로 옮겨 별도 CPU 프로세스 그룹 + 스레드풀에서 비동기 all-reduce·로깅

## 사례

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- 근거: [src/olmo_core/train/trainer.py · Trainer.metrics_collect_interval / async_bookkeeping / _bookkeeping_pg / _single_thread_pool / run_bookkeeping_op](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/train/trainer.py)
- 학습에 쓰는 법: RL·학습 루프의 매 스텝 .item() 로깅을 없애고 N스텝 묶음 비동기 처리로 GPU 유휴 제거.
- 함정: CPU 지원 백엔드(gloo) 필요 — 없으면 동기 경로.
- 함정: bookkeeping_soft_timeout(30 s)으로 느린 작업 경고.

```
metrics_collect_interval: int = 5
# Increasing this can improve throughput since logging metrics always requires a host-device sync.
...
log.info("Creating new process group for async bookkeeping")
```

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- 근거: [train_heading.py · callback(metric) / jax.experimental.io_callback(callback, None, metric)](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/train_heading.py)
- 학습에 쓰는 법: 지표는 업데이트당 한 번 작은 배열만 내보내고, 집계는 장치에서 끝낸 뒤 넘긴다.
- 함정: io_callback 은 순서 보장형이라 장치가 호스트 콜백 완료를 기다릴 수 있음 — 무거운 로깅은 GPU 유휴를 만든다(추정)
- 함정: 콜백 안에서 boolean 마스크 평균을 넘파이로 계산(호스트 비용)

```
def callback(metric):
    for k, v in metric["loss"].items():
        writer.add_scalar('loss/{}'.format(k), v, env_steps)
jax.experimental.io_callback(callback, None, metric)
```

