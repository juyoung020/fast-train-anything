# 토큰화(HTTP 서버)·스케줄(라우터)·추론·디토큰화를 서로 다른 프로세스로 분리해 GIL 경합 없이 전·후처리를 추론과 겹침 (`pipeline-process-split-tokenize-detokenize`)

- 분류: `postprocessing-reduction`
- 병목: `gpu-idle`, `postprocessing-cost`, `preprocessing-cost`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- 근거: [lightllm/server/router/manager.py · RouterManager.__init__ (zmq PULL/PUSH to detokenization)](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/router/manager.py), [lightllm/server/detokenization/decode.py · decode_token](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/detokenization/decode.py)
- 학습에 쓰는 법: 롤아웃 텍스트의 토큰화·디토큰화·보상 채점을 GPU 추론 프로세스 밖으로 빼 GPU 가 파이썬 후처리를 기다리지 않게 한다
- 함정: 프로세스 간 지연이 생기므로 무거운 데이터는 공유메모리로, 소켓은 알림만

```
self.zmq_recv_socket = context.socket(zmq.PULL)
self.send_to_detokenization = context.socket(zmq.PUSH)
```

