# 작업 완료 폴링 간격을 최근 작업 시간 평균의 1/10 로(1e-7~1 s 클립) — 바쁜 대기 없이 지연 약 10% (`adaptive-poll-interval`)

- 분류: `thread-sync-reduction`
- 병목: `python-overhead`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [facebookresearch/nevergrad](../../analyses/facebookresearch__nevergrad.md)

- 근거: [nevergrad/common/tools.py · Sleeper._get_advised_sleep_duration](https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/common/tools.py)
- 학습에 쓰는 법: 비동기 평가·학습 워커를 감시하는 컨트롤러 루프가 CPU 를 태우지 않으면서도 결과를 늦게 줍지 않게.

```
value = float(np.mean(self._queue))      # 최근 10개 작업 시간
return float(np.clip(value / self._num_waits, self._min, self._max))
```

