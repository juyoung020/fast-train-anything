# checkpoint — 순방향 중간값을 버리고 역방향에서 재계산(메모리↔시간 교환) (`activation-checkpoint-primitive`)

- 분류: `memory-saving`
- 병목: `activation-memory`
- 사용 저장소: 1개

## 사례

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- 근거: [autograd/differential_operators.py · checkpoint](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/differential_operators.py)
- 학습에 쓰는 법: 긴 롤아웃을 통째로 미분(BPTT·미분 가능 시뮬)할 때 구간별 checkpoint 로 메모리를 지평선 길이에 덜 비례하게.
- 함정: 역방향에서 순방향을 한 번 더 실행 — 계산량 약 1회 순방향 추가

```
def checkpoint(fun):
    def wrapped_grad(argnum, ans, args, kwargs):
        return make_vjp(fun, argnum)(*args, **kwargs)[0]
    wrapped = primitive(fun)
    defvjp_argnum(wrapped, wrapped_grad)
    return wrapped
```

