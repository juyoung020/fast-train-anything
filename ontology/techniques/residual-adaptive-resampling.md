# 잔차 큰 점은 남기고 나머지는 새로 뽑는 R3 콜로케이션 재표본(개수 고정) (`residual-adaptive-resampling`)

- 분류: `training-loop`
- 병목: `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- 근거: [pina/_src/callback/refinement/r3_refinement.py · R3Refinement.sample](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/callback/refinement/r3_refinement.py)
- 학습에 쓰는 법: 학습 초기조건·시나리오 풀을 손실(실패율) 큰 것은 유지하고 나머지는 새로 뽑는 커리큘럼에 그대로
- 함정: 점 개수를 초기 개체 수로 고정해 메모리·배치 모양 유지(재컴파일·재할당 방지)
- 함정: sample_every 에폭마다 잔차 전체 평가 비용

```
mask = (residuals >= residuals.mean()).flatten()
high_residual_pts = current_points[mask]
num_new_pts = max(num_old_points - len(high_residual_pts), 0)
samples = domain.sample(num_new_pts, "random").to(device)
```

