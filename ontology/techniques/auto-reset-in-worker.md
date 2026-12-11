# 종료된 환경은 다음 send 때 워커 안에서 자동 리셋 (`auto-reset-in-worker`)

- 분류: `training-loop`
- 병목: `host-sync`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- 근거: [envpool/core/async_envpool.h · worker loop (reset = action->force_reset || env->IsDone())](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h)
- 학습에 쓰는 법: 학습 루프에서 done 처리용 파이썬 분기를 없애고 환경 계층에서 리셋을 끝낸다
- 함정: 리셋 스텝에서는 받은 행동이 버려지고 첫 관측이 반환됨(다음 스텝 자동 리셋 방식) — GAE 마스크를 이에 맞춰야 함

```
bool reset = action->force_reset || env->IsDone();
env->EnvStep(state_buffer_queue_.get(), action->order, reset, action->force_reset);
```

