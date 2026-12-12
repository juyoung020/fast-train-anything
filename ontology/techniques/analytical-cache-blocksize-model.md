# SVE 블록 크기를 캐시 연관도(W)·세트 수(N)·라인 크기(C) 로 해석적으로 계산: kc = floor((W_L1-1)/(1+nr/mr))·N_L1·C_L1 (`analytical-cache-blocksize-model`)

- 분류: `cache-blocking`
- 병목: `cache-miss`
- 사용 저장소: 1개

다른 이름: SVE 블록 크기를 캐시 연관도(W)·세트 수(N)·라인 크기(C) 로 해석적으로 계산: kc = floor((W_L1-1)/(1+nr/mr))·N_L1·C_L1, mc 는 L2 에 남는 웨이 수로

## 사례

### [flame/blis](../../analyses/flame__blis.md)

- 근거: [kernels/armsve/3/bli_armsve_utils.c · BLIS_SVE_W_L1 / k_c / m_c 계산](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/armsve/3/bli_armsve_utils.c)
- 학습에 쓰는 법: 새 Arm 서버에서 자동 튜닝 없이 캐시 기하만으로 블록 크기 초기값
- 함정: 환경 변수(BLIS_SVE_W_L1 등) 로 캐시 기하를 덮어쓸 수 있으나 틀리면 성능 급락

```
dim_t k_c = (dim_t)( floor((W_L1 - 1.0)/(1.0 + (double)n_r/m_r)) * N_L1 * C_L1 ) ...
dim_t C_Ac = W_L2 - 1 - ceil( (2.0 * k_c * n_r * S_Data)/(C_L2 * N_L2) );
dim_t m_c = C_Ac * (N_L2 * C_L2)/(k_c * S_Data);
```

