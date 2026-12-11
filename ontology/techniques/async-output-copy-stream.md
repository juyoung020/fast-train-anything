# 출력 GPU→CPU 복사를 별도 스트림·고정 메모리 non_blocking 으로, 이벤트로 준비 확인 (`async-output-copy-stream`)

- 분류: `launch-sync`
- 병목: `host-sync`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

