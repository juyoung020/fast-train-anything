# 고정 스텝 Adams–Bashforth 가 쌓인 이력 수에 따라 1차(Euler)부터 차수를 올림 — 스텝당 함수 평가 1 회 (`adams-bashforth-order-rampup`)

- 분류: `integrator-solver`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [DLR-AE/LoadsKernel](../../analyses/DLR-AE__LoadsKernel.md)

- 근거: [loadskernel/integrate.py · AdamsBashforth.time_step](https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/integrate.py)
- 학습에 쓰는 법: 우변 평가가 비싼 시뮬(공력 표·신경망 대리)은 RK4(4 회) 대신 AB(1 회)로 스텝 비용을 줄일 수 있다.
- 함정: 다단계법은 리셋·불연속(접촉) 뒤 이력을 비워 다시 1 차부터 시작해야 함
- 함정: 추정: 안정 영역이 RK4 보다 좁음

```
# Je nach dem wie viele zurückliegende Schritte verfügbar sind, wird die Ordnung des Verfahrens erhöht.
if self.i == 1:
    y1 = y0 + h * self.dy[-1]
elif self.i == 2:
    y1 = y0 + h * (3.0 / 2.0 * self.dy[-1] - 1.0 / 2.0 * self.dy[-2])
```

