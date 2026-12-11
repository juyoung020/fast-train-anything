# jit 루프 안에서 jax.debug.callback 으로 지표만 호스트에 비동기 전달 (`device-callback-logging`)

- 분류: `postprocessing-reduction`
- 병목: `host-sync`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [luchris429/purejaxrl](../../analyses/luchris429__purejaxrl.md)

- 근거: [purejaxrl/ppo.py · jax.debug.callback(callback, metric)](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py)
- 학습에 쓰는 법: 학습 전체가 jit 일 때 로깅을 루프 밖으로 빼지 않고 콜백으로 처리
- 함정: 콜백 안 무거운 작업(그림·파일 쓰기)은 학습을 지연시킬 수 있음(추정)

```
jax.debug.callback(callback, metric)
```

