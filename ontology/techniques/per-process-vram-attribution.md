# 프로세스별 VRAM·GPU 활동 귀속(OS 카운터·NVML·DRM fd 스캔) (`per-process-vram-attribution`)

- 분류: `diagnose`
- 병목: `measurement-error`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [shanselman/gputaskman](../../analyses/shanselman__gputaskman.md)

- 근거: [src/gputaskman/collector.py · Collector (drm scan_budget, NVML 장치 스윕)](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/collector.py), [src/gputaskman/nvml.py · NvmlReader.sample](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/nvml.py), [src/gputaskman/pdh.py · Windows GPU 성능 카운터](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/pdh.py)
- 학습에 쓰는 법: GPU 를 여러 학습·추론 작업이 공유할 때 누가 VRAM 을 쥐고 있는지 프로세스 단위로 확인하고, 모니터링 자체 오버헤드를 예산으로 묶는다.
- 함정: NVML 로 설명 못하는 GPU 를 매번 스윕하면 장치당 약 60 ms(collector.py 주석) — 스캔 예산으로 제한
- 함정: llama-server 의 /slots 를 계속 폴링하면 유휴 언로드가 안 됨(#141 주석)

