# 스칼라 입력만 복소스텝 편미분, 나머지는 해석적 (`complex-step-derivative`)

- 분류: `differentiation`
- 병목: `developer-time`, `numerical-drift`
- 사용 저장소: 3개

다른 이름: complex-step 으로 구성 텐서(재료 접선) 계산 / 복소수 스텝 미분 / 스칼라 입력만 복소스텝 편미분, 나머지는 해석적

## 사례

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- 근거: [src/math/complexStepConsMat.m · complexStepConsMat](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/math/complexStepConsMat.m)
- 학습에 쓰는 법: 수식으로 미분하기 번거로운 물성 모델의 접선을 기계 정밀도로 얻어 뉴턴 수렴을 2차로 유지한다.
- 함정: 응력 함수가 복소 입력에 해석적이어야 함(abs·max 같은 비해석 함수 금지)

```
compStep = 1e-10;
EgreenComp = Egreen + compStep * direction * j;
Scomp = feval(stressFun, consParams, EgreenComp, 0);
dsde = mat2voigt(imag(Scomp) / compStep, 1);
```

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- 근거: [openaerostruct/aerodynamics/eval_mtx.py · declare_partials(vel_mtx_name, "alpha", method="cs")](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/eval_mtx.py)
- 학습에 쓰는 법: 입력 차원이 1인 항은 해석적 미분을 손으로 쓰지 말고 복소스텝 1회로 정확한 미분.

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/pysolver_view/numerical_differentiation.py · complex_step_derivative](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/numerical_differentiation.py)
- 학습에 쓰는 법: 자동미분이 없는 레거시 모델에서 절단오차 없는 기울기를 얻는 방법. 시스템 식별 기울기 검증용
- 함정: 함수 안에 abs·비교·CoolProp 같은 실수 전용 호출이 있으면 쓸 수 없음
- 함정: 전진차분 기본 스텝 sqrt(eps), 중앙차분 eps^(1/3)로 구분해 둠

```
abs_step = np.finfo(float).eps
x_step = x.astype(np.complex128)
x_step[i] += abs_step[i] * 1j
df[:, i] = np.imag(np.atleast_1d(function_handle(x_step))) / abs_step[i]
```

