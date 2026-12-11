# ACT 누적 정지확률로 위치별 반복 중단, 전부 멈추면 루프 탈출 (`act-halting-early-exit`)

- 분류: `divergence`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- 근거: [open_mythos/main.py · ACTHalting / recurrent loop (halted, cumulative_p, still_running)](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/open_mythos/main.py)
- 학습에 쓰는 법: 반복 풀이·적응 계산량 모델에서 개체별 마스크로 기여를 끊고, 전체 탈출 검사는 N 반복마다로 줄여 동기화 비용을 낮춘다.
- 함정: halted.all() 은 GPU→CPU 동기화를 매 반복 유발
- 함정: 멈춘 위치도 텐서 연산은 계속 수행(마스크만) — 실제 연산 절약은 전부 멈췄을 때만

```
still_running = ~halted
# Gate by still_running so halted positions contribute exactly once
if halted.all() and kv_cache is None:
    break
```

