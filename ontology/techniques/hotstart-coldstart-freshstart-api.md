# 생성 C API 에 hotstart/coldstart/freshstart 세 가지 초기화 경로 (`hotstart-coldstart-freshstart-api`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/impact](../../analyses/meco-group__impact.md)

- 근거: [impact/mpc.py · {prefix}hotstart / {prefix}coldstart / {prefix}freshstart (생성 C 템플릿)](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- 학습에 쓰는 법: 학습 루프에서 MPC 를 매 스텝 부를 때 hot(직전 해)/fresh(명목 궤적)/cold(쌍대 리셋)를 상황별로 고른다.
- 함정: hotstart 는 이전 해를 시프트 없이 그대로 복사한다(시간 시프트 없음)
- 함정: export 에서 hotstart_symbol = lam_g 직후 MX(0,1) 로 덮어써 쌍대(라그랑주 승수) 웜스타트는 꺼져 있다

```
void {prefix}hotstart({prefix}struct* m) {{
  memcpy(m->x_initial_guess->data, m->x_opt->data, ...);
  memcpy(m->u_initial_guess->data, m->u_opt->data, ...);
  memcpy(m->hotstart_in, m->hotstart_out, ...);
}}
```

