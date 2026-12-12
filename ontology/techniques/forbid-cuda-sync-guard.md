# 핫 경로를 forbid_cuda_sync() 스코프로 감싸 torch.cuda.set_sync_debug_mode('error') (`forbid-cuda-sync-guard`)

- 분류: `verification`
- 병목: `host-sync`
- 사용 저장소: 1개

다른 이름: 핫 경로를 forbid_cuda_sync() 스코프로 감싸 torch.cuda.set_sync_debug_mode('error') — 숨은 호스트 동기화를 즉시 예외로(스레드별 스택 중재로 중첩·교차 안전)

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [tests/test_cuda_sync_guards.py · forbid_cuda_sync / allow_cuda_sync / _sync_debug_arbiter](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/tests/test_cuda_sync_guards.py)
- 학습에 쓰는 법: 학습 스텝 안 .item()/.tolist()/bool(tensor) 같은 숨은 동기화를 CI 에서 잡는다.
- 함정: 전역 모드 저장/복원 방식은 스레드 교차 시 error 가 새어 나감 — 스레드별 스택 중재기 필요(테스트로 고정).

```
with forbid_cuda_sync():
    assert fake_mode["mode"] == "error"
    with allow_cuda_sync():  # inner allow overrides outer forbid
        assert fake_mode["mode"] == "default"
```

