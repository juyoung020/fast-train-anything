# lax.scan unroll 인자로 루프 본문 펼치기 (`scan-unroll`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/lax/control_flow/loops.py · scan(unroll: int | bool = 1)](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/lax/control_flow/loops.py)
- 학습에 쓰는 법: 짧은 본문의 시뮬 하위 스텝 scan 은 unroll 을 2~8 로 올려 루프 오버헤드·융합 기회를 바꾼 뒤 측정한다.
- 함정: 펼칠수록 컴파일 시간·코드 크기 증가

