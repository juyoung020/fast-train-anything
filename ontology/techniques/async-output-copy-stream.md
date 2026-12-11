# 출력 GPU→CPU 복사를 별도 스트림·고정 메모리 non_blocking 으로, 이벤트로 준비 확인 (`async-output-copy-stream`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `host-sync`, `pcie-transfer`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: 샘플 토큰을 copy_to_host_async 로 먼저 띄우고 다음 step 진행, 디토큰화는 별도 스레드가 한 스텝 늦게 / 출력 GPU→CPU 복사를 별도 스트림·고정 메모리 non_blocking 으로, 이벤트로 준비 확인

## 사례

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- 근거: [jetstream/core/orchestrator.py · _generate_thread: sampled_tokens.copy_to_host_async()](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/core/orchestrator.py)
- 학습에 쓰는 법: 보상/로그용 장치 값을 비동기로 호스트에 내리고 소비는 다음 반복에서

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [vllm/v1/worker/gpu/async_utils.py · AsyncOutput.__init__](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/async_utils.py)
- 학습에 쓰는 법: 스케줄러가 다음 스텝을 준비하는 동안 이전 스텝 결과 복사를 숨긴다(롤아웃 결과 회수도 같다)
- 함정: 주 스트림에서 계산된 값만 복사 스트림이 옮기도록 wait_stream 순서를 지켜야 한다

```
with stream(copy_stream, main_stream):
    copy_stream.wait_stream(main_stream)
    ... v.to("cpu", non_blocking=True)
    self.copy_event.record(copy_stream)
```

