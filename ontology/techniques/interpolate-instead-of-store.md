# 세 번째 수열(x)을 저장하지 않고 y·z 의 lerp 로 왕복 복원해 메모리를 기본 옵티마이저와 같게 (`interpolate-instead-of-store`)

- 분류: `memory-saving`
- 병목: `optimizer-state-memory`
- 사용 저장소: 1개

## 사례

### [facebookresearch/schedule_free](../../analyses/facebookresearch__schedule_free.md)

- 근거: [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.eval](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py), [schedulefree/adamw_schedulefree.py · AdamWScheduleFree.train](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py)
- 학습에 쓰는 법: 평균 가중치를 별도 버퍼 없이 파라미터 버퍼 하나를 모드 전환으로 재해석.
- 함정: 부동소수 왕복 오차 — Reference 판은 메모리를 더 쓰는 대신 수치적으로 안정(연구용 권장)
- 함정: fp16 캐시 파라미터를 쓰는 코드(GradScaler 일부)는 캐시를 수동 갱신해야 함

```
# eval:  p.lerp_(end=state['z'], weight=1-1/beta1)
# train: p.lerp_(end=state['z'], weight=1-beta1)
```

