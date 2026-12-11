# 시간 적분 상태 갱신을 TwoSum 보상 합(하이·로 레지스터)으로 (`compensated-state-accumulation`)

- 분류: `precision`
- 병목: `numerical-drift`
- 사용 저장소: 2개

다른 이름: madder — Kahan 보상 곱셈-덧셈(오차 항 e 를 따로 누적), NEON badder 변형 / 시간 적분 상태 갱신을 TwoSum 보상 합(하이·로 레지스터)으로

## 사례

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- 근거: [llamafile/tinyblas_cpu.h · madder / badder](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h)
- 학습에 쓰는 법: 저정밀 누적의 오차 보정
- 함정: -ffast-math 는 보상 항을 대수적으로 지워 버림

```
U y = sub(mul(a, b), *e);
U t = add(c, y);
*e = sub(sub(t, c), y);
```

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- 근거: [pyfr/integrators/kernels/add_with_comp.mako · add_with_comp](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/kernels/add_with_comp.mako), [pyfr/backends/base/makoutil.py · compadd, twosum, fasttwosum](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/makoutil.py), [pyfr/integrators/explicit/steppers.py · TVDRK3Stepper.step (comp_accum)](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/explicit/steppers.py)
- 학습에 쓰는 법: FP32 GPU 시뮬에서 긴 에피소드 동안 위치·시간 누적 오차를 보상 합으로 줄여 FP64 없이 버틴다
- 함정: --fmad=true·fast-math가 TwoSum을 망가뜨리므로 fp-precise 영역 표시 필수
- 함정: 보상 항 레지스터만큼 메모리·대역폭 증가

```
def twosum(context, a, b, s, e):
    return (f'{s} = {a} + {b};\n'
            f'{e} = ({a} - ({s} - ({s} - {a}))) + ({b} - ({s} - {a}));')
# 생성 코드는 '#pragma pyfr fp-precise' 블록으로 감싸 재결합 최적화 차단
```

