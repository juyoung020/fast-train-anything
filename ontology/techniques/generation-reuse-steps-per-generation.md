# 생성 배치를 steps_per_generation×num_iterations 번 재사용(생성 빈도 낮추기) (`generation-reuse-steps-per-generation`)

- 분류: `training-loop`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [trl/trainer/grpo_trainer.py · _prepare_inputs (generate_every, _buffered_inputs)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py)
- 학습에 쓰는 법: 비싼 롤아웃 한 번으로 여러 그래디언트 누적·여러 에폭을 돌려 생성 비용을 상각
- 함정: num_iterations>1 이면 오프폴리시가 되어 old_per_token_logps 와 클리핑이 필요

```
generate_every = self.args.steps_per_generation * self.num_iterations
if self._step % generate_every == 0 or self._buffered_inputs is None:
```

