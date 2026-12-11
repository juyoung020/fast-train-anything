# 최근 128스텝 손실·기울기 노름 평균+6σ 초과 시 step_factor=0 텐서를 곱해 호스트 동기 없이 갱신 생략 (`loss-spike-skip-update`)

- 분류: `training-loop`
- 병목: `host-sync`, `numerical-drift`
- 사용 저장소: 2개

다른 이름: 손실·기울기 노름의 z-score 이상치면 해당 스텝 갱신을 건너뜀 / 최근 128스텝 손실·기울기 노름 평균+6σ 초과 시 step_factor=0 텐서를 곱해 호스트 동기 없이 갱신 생략

## 사례

### [allenai/OLMo-core](../../analyses/allenai__OLMo-core.md)

- 근거: [src/olmo_core/optim/skip_step_optimizer.py · SkipStepOptimizer.get_step_factor (rolling_interval_length=128, sigma_factor=6)](https://github.com/allenai/OLMo-core/blob/2510b6347c09f4ee93790427deb6aeadf22566c8/src/olmo_core/optim/skip_step_optimizer.py)
- 학습에 쓰는 법: 조건부 갱신을 장치 텐서 마스크로 — RL의 조기종료·클리핑 판정에도 같은 요령.
- 함정: if 분기 대신 곱셈 마스크로 써야 동기가 생기지 않는다(docstring tip).

```
loss_std, loss_mean = torch.std_mean(torch.stack(self._losses[:-1]))
step_factor = torch.logical_and(
    (self.latest_loss - loss_mean) <= self.sigma_factor * loss_std,
    (self.latest_grad_norm - grad_norm_mean) <= self.sigma_factor * grad_norm_std,)
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [train_gpt2.cu · skip_update_lossz / skip_update_gradz](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu), [llmc/outlier_detector.h · OutlierDetector](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/outlier_detector.h)
- 학습에 쓰는 법: 긴 사전학습·RL에서 드문 폭주 배치가 파라미터를 망치지 않게 하는 값싼 안전장치.
- 함정: 기본 0(꺼짐).

