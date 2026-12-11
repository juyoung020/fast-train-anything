# vrcp14pd 근사 역수 + FMA Newton-Raphson 1회로 필요한 정밀도만큼만 나눗셈 (`reciprocal-newton-raphson`)

- 분류: `precision`
- 병목: `instruction-throughput`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- 근거: [https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html · Optimization Reference Manual — 나눗셈·역수 근사 장(예제 코드 = 이 저장소)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html), [chap18/ex33/double_div_14.s · double_div_14 (14비트, NR 없음)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex33/double_div_14.s), [chap18/ex33/double_div_26.s · double_div_26 (NR 1회)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex33/double_div_26.s)
- 학습에 쓰는 법: 시뮬 내부 나눗셈·정규화가 많은 핫루프에서 오차 허용 범위만큼만 정밀도를 사서 처리량 확보
- 함정: 14/26/52/53비트 판이 따로 — 53비트(IEEE 정확)가 필요하면 vdivpd가 나을 수 있음
- 함정: 결과 비트가 vdivpd와 다름 → 비트 결정성 검증과 충돌

```
vrcp14pd zmm2, zmm1          ; 1/b 근사 (14비트)
vmulpd   zmm3, zmm0, zmm2    ; q0 = a * r
vmovapd  zmm4, zmm0
vfnmadd231pd zmm4, zmm3, zmm1 ; e = a - q0*b
vfmadd231pd  zmm3, zmm4, zmm2 ; q1 = q0 + e*r
```

