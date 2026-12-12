# 재귀(y[t]가 y[t-1]에 의존) 예측은 작은 벡터 연산이라 GPU 런치 오버헤드가 지배 → 입력을 한 번에 CPU 로 옮겨 NumPy 로 돌리고 결과만… (`sequential-loop-cpu-fallback`)

- 분류: `postprocessing-reduction`
- 병목: `latency-bound`, `launch-overhead`
- 사용 저장소: 1개

다른 이름: 재귀(y[t]가 y[t-1]에 의존) 예측은 작은 벡터 연산이라 GPU 런치 오버헤드가 지배 → 입력을 한 번에 CPU 로 옮겨 NumPy 로 돌리고 결과만 원래 장치·네임스페이스로 반환

## 사례

### [wilsonrljr/sysidentpy](../../analyses/wilsonrljr__sysidentpy.md)

- 근거: [sysidentpy/narmax_base.py · BaseMSS._predict (requires_recursive_fallback) / _predict_on_cpu](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/sysidentpy/narmax_base.py)
- 학습에 쓰는 법: 작은 순차 루프(롤아웃 후 재귀 평가 등)는 GPU 에서 스텝마다 커널 띄우지 말고 한 번 내려 CPU 로 — 또는 루프 전체를 한 커널로.
- 함정: 1-step 예측은 백엔드 네이티브 유지(병렬 가능)
- 함정: 동등성: CUDA 대비 최대 차 5.55e-16(문서 표)

```
Sequential NARX prediction (free-run and n-step-ahead) is inherently
recursive: y[t] depends on y[t-1].  Each iteration operates on a tiny
regressor vector, so GPU kernel-launch overhead dominates and makes the
loop slower than NumPy. ... Inputs are transferred
once, prediction runs on a shallow model copy, and the result is returned
in the caller's original namespace and device.
```

