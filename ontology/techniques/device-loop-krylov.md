# 오른쪽 전처리 GMRES 의 Arnoldi 를 lax.fori_loop, 재시작을 lax.while_loop 로 — 호스트 왕복 없음 (`device-loop-krylov`)

- 분류: `launch-sync`
- 병목: `host-sync`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/solvers/krylov.py · gmres_right (lax.fori_loop(0, restart, arnoldi, ...), lax.while_loop(unconverged, ...))](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/krylov.py)
- 학습에 쓰는 법: 반복 솔버·롤아웃 수렴 루프를 장치 while_loop 로 jit 안에 넣어 반복마다 동기화 제거.
- 함정: 오른쪽 전처리라 실제 잔차 |b−Ax| 를 최소화(왼쪽 전처리의 전처리 잔차 착시 없음).

