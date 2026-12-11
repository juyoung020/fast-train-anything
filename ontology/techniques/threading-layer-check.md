# Numba 가 느린 workqueue 스레딩 레이어로 떨어지면 UserWarning (TBB/OpenMP 없음 감지), 설정을 디버그 로그로 (`threading-layer-check`)

- 분류: `diagnose`
- 병목: `launch-overhead`
- 사용 저장소: 1개

## 사례

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- 근거: [pterasoftware/_aerodynamics_functions.py · report_thread_settings](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py)
- 학습에 쓰는 법: Numba/OpenMP 기반 환경은 시작 시 실제 스레딩 백엔드를 확인·경고.
- 함정: tbb 가 설치돼 있어도 로드 실패 시 workqueue 로 떨어짐

```
That layer charges a large fixed cost to every parallel kernel launch, no matter how
small the launch or how few threads it uses, which slows every simulation.
```

