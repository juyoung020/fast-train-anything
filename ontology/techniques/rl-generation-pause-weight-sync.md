# RL 학습기용 생성 일시정지·진행 중 요청 중단/재개·가중치 갱신 RPC 제어기 (`rl-generation-pause-weight-sync`)

- 분류: `training-loop`
- 병목: `communication`, `gpu-idle`
- 사용 저장소: 1개

## 사례

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- 근거: [lightllm/server/httpserver/rl_controller.py · HttpRlController.pause_generation, continue_generation, _GenerationPauseGate](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/httpserver/rl_controller.py)
- 학습에 쓰는 법: 비동기 RL 에서 추론 서버를 내리지 않고 정책 가중치만 갈아 끼워 재기동 비용을 없앤다
- 함정: 일시정지 중 들어온 요청을 버릴지(abort) 기다리게 할지 정해야 한다(snapshot_and_abort_pending_requests)

