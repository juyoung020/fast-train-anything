# 가속기마다 직렬 작업자 1개(submit_serial)인 장치 스레드 풀 (`per-device-serial-worker-pool`)

- 분류: `thread-sync-reduction`
- 병목: `gpu-idle`, `load-imbalance`, `thread-oversubscription`
- 사용 저장소: 1개

다른 이름: 가속기마다 직렬 작업자 1개(submit_serial)인 장치 스레드 풀 — 층 복제본을 GPU 여러 장에 두고 보정 배치를 데이터 병렬로 순전파, 실패 시 모든 future 드레인

## 사례

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- 근거: [gptqmodel/looper/forward_executor.py · ForwardExecutor (device_thread_pool.submit_serial)](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/looper/forward_executor.py), [gptqmodel/utils/threadx.py · _DeviceWorker](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/utils/threadx.py)
- 학습에 쓰는 법: GPU 마다 스레드 하나만 붙여 과다 스레드·컨텍스트 경합 없이 여러 GPU 를 동시에 채운다(다중 GPU 평가·보정)
- 함정: cuSOLVER 등 라이브러리 핸들은 작업자 스레드에서 워밍업 필요(scripts/repro_cusolver_threadx_warmup.py)

```
submitter = (
    device_thread_pool.submit_serial
    if device.type in ("cuda", "xpu", "npu", "mps")
    else device_thread_pool.submit
)
# Drain every already-submitted worker before propagating the first failure
```

