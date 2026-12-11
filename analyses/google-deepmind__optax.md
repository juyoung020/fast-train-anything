# google-deepmind/optax

## 개요
JAX 그래디언트 변환 조합 라이브러리. 모든 변환이 (init, update) 순수 함수라 jit 한 그래프 안에 들어가며, 분기·하이퍼파라미터 변경도 장치 배열로 처리해 재컴파일·호스트 동기화를 피한다.

## 속도 주장
수치 없음.

## 기법
1. **Muon NS** (_muon.py): `a = x @ x.T; b = c1*a + c2*a@a; return c0*x + b@x`. f(X)=f(Xᵀ)ᵀ 이므로 rows>cols 면 전치해 짧은 변 Gram 만. 첫 반복만 AOL/Schatten 전처리(`lax.cond(i==0, ...)`). MuonDimensionNumbers 로 임의 텐서 축을 행렬로 재배열. scale_by_shape 로 폭 전이·RMS 일치.
2. **MultiSteps 분기 없는 누적** (branchless-emit-mask-accumulation): `emit = mini_step == k-1`, 상태는 `jnp.where(emit, new, old)`, 누적 버퍼는 `(1-emit)*ga` 로 리셋, 업데이트는 `emit*ga`. 한 그래프라 재컴파일 없음. 대신 내부 옵티마이저는 매 미니스텝 계산됨(비싼 옵티마이저면 낭비).
3. **비유한 업데이트 건너뛰기** (nonfinite-update-skip): 장치 불리언으로 스텝 생략.
4. **inject_hyperparams** (device-tensor-hyperparams): 실수 하이퍼파라미터를 상태로 → 학습 중 lr 교체 재컴파일 없음. 정수·bool·callable 은 static.
5. **microbatch** (scan-microbatch-accumulation): 배치를 (n, m) 으로 접어 fori_loop. grad 는 바깥에서 microbatch 해야 잔차 저장 폭발을 피함.
6. **multi_transform / masked**: Muon+Adam 혼합 그룹.
7. **flatten** (flatten-params-single-vector): 파라미터를 한 벡터로 이어 작은 텐서 다수의 커널 호출을 줄임.
8. contrib: schedule_free, sophia, prodigy, dadapt, mechanic, ademamix, adopt, galore 등.

## 학습에 쓰는 법
- 핫 리로드 lr 은 inject_hyperparams 패턴(장치 텐서)으로.
- 누적은 emit 마스크로 그래프 하나에.
- NaN 스텝은 skip_not_finite 로 장치 안에서 무시.

## 출처
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_accumulation.py
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/schedules/_inject.py
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/microbatching/_microbatching.py
- https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_layouts.py
