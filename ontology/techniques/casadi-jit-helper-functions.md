# CasADi 도우미 함수 JIT(-O3, ccache gcc) (`casadi-jit-helper-functions`)

- 분류: `jit-compilation`
- 병목: `python-overhead`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- 근거: [fatrop_nlpsol.py · #options["jit"] = True; "jit_options": {"flags": ["-O3"],"compiler": "ccache gcc"}](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py)
- 학습에 쓰는 법: 같은 OCP 를 수천 번 푸는 데이터 생성 루프에서 CasADi 함수(동역학·Jacobian·Hessian)를 C 로 JIT 해 해석 오버헤드를 없애고, ccache 로 재시작 때 재컴파일을 피한다.
- 함정: 데모에선 주석 처리. jit_temp_suffix=False 로 파일명이 고정돼야 ccache 가 재사용한다

```
#options["jit"] = True
#options["jit_temp_suffix"] = False
#options["jit_options"] = {"flags": ["-O3"],"compiler": "ccache gcc"}
```

