# 타이머 시그널이 네이티브 호출 동안 지연되는 성질로 줄별 파이썬/네이티브 시간 분리 (`signal-deferral-python-native-split`)

- 분류: `diagnose`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [plasma-umass/scalene](../../analyses/plasma-umass__scalene.md)

- 근거: [scalene/scalene_cpu_profiler.py · python_time, c_time 계산부](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/scalene/scalene_cpu_profiler.py)
- 학습에 쓰는 법: 줄별 '파이썬 % vs 네이티브 %'로 numpy/torch 호출로 이미 빠른 줄과 순수 파이썬 루프 줄을 구분해 벡터화 대상 선정
- 함정: 신호가 마침 파이썬 실행 중에 오면 앞서 쓴 C 시간이 0으로 잡힘 → CALL 명령 위치로 보정

```
# python_time ≈ last_cpu_interval, c_time = 신호가 미뤄진 초과 CPU 시간
python_time = last_cpu_interval
c_time = max(elapsed.virtual - python_time, 0)
# 벽시계 모드: CALL 명령 직후면 전부 네이티브로
```

