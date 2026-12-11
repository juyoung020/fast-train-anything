# 커널 스레드 상한 = 풀 폭의 3/4 — 모든 논리코어를 쓰면 배경 작업 하나에 closing barrier 가 지연 (`thread-ceiling-below-cores`)

- 분류: `thread-sync-reduction`
- 병목: `straggler`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- 근거: [pterasoftware/_aerodynamics_functions.py · get_kernel_thread_ceiling](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_aerodynamics_functions.py)
- 효과: claim: 비유휴 조건에서 시험한 모든 경우 가장 빠른 폭(수치 미공개); source: pterasoftware/_aerodynamics_functions.py; conditions: 저장소 서술
- 학습에 쓰는 법: 학습 프로세스(GPU 드라이버·로거·데이터 스레드)와 같은 머신에서 CPU 시뮬 스레드를 전 코어에 깔지 말 것 — barrier 지연.
- 함정: 수치는 주석에만, 측정 데이터 미공개

```
A team that claims every logical processor stalls on its closing barrier whenever anything
else on the machine wants CPU time, because the scheduler delays one member and the
barrier waits for that laggard. Three quarters leaves enough slack to absorb
realistic background bursts, and it costs nothing where it binds, having measured as
the fastest width in every non-idle condition tested.
```

