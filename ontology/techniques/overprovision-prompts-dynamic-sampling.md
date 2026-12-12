# 동적 샘플링(전부 맞음/전부 틀림 그룹 폐기)에 대비해 추가 프롬프트를 상한(max_additional_running_prompts)까지 미리 띄우고 (`overprovision-prompts-dynamic-sampling`)

- 분류: `scheduling-batching`
- 병목: `gpu-idle`, `sample-efficiency`
- 사용 저장소: 1개

다른 이름: 동적 샘플링(전부 맞음/전부 틀림 그룹 폐기)에 대비해 추가 프롬프트를 상한(max_additional_running_prompts)까지 미리 띄우고, 배치가 차면 남은 요청 abort

## 사례

### [alibaba/ROLL](../../analyses/alibaba__ROLL.md)

- 근거: [roll/distributed/scheduler/generate_scheduler.py · ReplayBuffer._check_send_new_request / abort / gc](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/scheduler/generate_scheduler.py)
- 학습에 쓰는 법: 걸러지는 그룹 때문에 배치를 다시 생성하는 왕복을 없앤다(DAPO 동적 샘플링 비용 감소).
- 함정: gc 는 그룹의 모든 프롬프트가 정상 abort 된 뒤에만 그룹을 지움 — 순서 어기면 응답 유실

```
elif self.is_use_additional_prompts and self.batch_size > 0 and (
    self.running_prompts + self.running_extra_prompts < self.max_additional_running_prompts):
    return True
```

