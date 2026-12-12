# 9계수 NASA 열역학 다항식과 도함수를 공유 logT 인자를 받는 Fortran elemental Horner 형식으로 작성해 거듭제곱 호출 제거 및 벡터화… (`horner-elemental-thermo-fit`)

- 분류: `vectorization`
- 병목: `instruction-throughput`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 9계수 NASA 열역학 다항식과 도함수를 공유 logT 인자를 받는 Fortran elemental Horner 형식으로 작성해 거듭제곱 호출 제거 및 벡터화 유도

## 사례

### [nasa/cea](../../analyses/nasa__cea.md)

- 근거: [source/fits.f90 · calc_cp](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/fits.f90), [source/fits.f90 · calc_enthalpy](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/fits.f90), [source/fits.f90 · calc_gibbs_energy](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/fits.f90)
- 학습에 쓰는 법: 고빈도 물성·상태방정식 다항식 평가에서 pow() 호출을 FMA 친화적 Horner 곱셈-덧셈 연쇄로 대체해 CPU/GPU 처리량을 높인다.
- 함정: 호출자(mixture_calc_thermo)가 물성별로 구간 탐색과 log(T)를 중복 호출하면 elemental Horner의 이점이 일부 상쇄됨

```
elemental function calc_enthalpy(self, T, logT) result(h)
    h = self%a7/5.0d0
    h = T*h + self%a6/4.0d0
    ...
    h = h/T + self%a2*logT
```

