# lululxvi/deepxde 분석

- 커밋 01a6e087953a2587313c42b4805a0ddcd42df1b5 / 별 4.5k / LGPL-2.1 / relevance: core

## 개요
PINN, hPINN, DeepONet, MIONet, 다중 충실도 NN 등을 5개 텐서 백엔드에서 제공. 속도 관련 핵심은 "도함수를 덜 계산하기"(지연·캐시 야코비안, ZCS)와 "같은 스텝으로 더 수렴하기"(RAR 적응 샘플링, Adam→L-BFGS, NNCG).

## 속도 주장
저장소 내 수치 주장 없음(ZCS 는 arXiv 2311.00860 인용만).

## 기법
1. **지연·캐시 야코비안** (`gradients/jacobian.py`): J[i,j] 를 필요할 때만, (ys,xs) 쌍별 인스턴스 재사용. PyTorch 는 반복마다 초기화(누수 방지).
2. **ZCS** (`zcs/gradient.py` `LazyGrad`): ω = Σ u·a 의 z 에 대한 도함수를 낮은 차수부터 캐시(`cached_omega_grads`) — 좌표 배치 전체 대신 스칼라 이동에 대해 미분.
3. **RAR/재샘플** (`callbacks.py` `PDEPointResampler`).
4. **Adam→L-BFGS** (`model.compile`, tfp/scipy 최적화기).
5. **NNCG** (`optimizers/pytorch/nncg.py`): 랜덤 Nyström 근사 헤시안을 전처리로 쓰는 PCG + Armijo.
6. **XLA jit 자동**(`config.py`: GPU 있으면 켬), JAX `@jax.jit` 학습 스텝.
7. **Horovod 약한 스케일링**.
8. **저불일치 샘플**(Hammersley/Sobol/Halton/LHS).

## 검증
- tests/ 백엔드별. 정량 벤치 없음.

## 반면교사
- PyTorch 야코비안 캐시 재사용 시 메모리 누수(주석).

## 학습에 쓰는 법
물리 손실을 쓰는 학습(PINN 보조 손실, 미분 가능 시뮬 대리모델)에서 도함수 캐시·ZCS 로 그래프 축소, 오차 큰 영역 재샘플, 결정론 손실은 L-BFGS/NNCG 로 마무리.

## 출처
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/gradients/jacobian.py
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/zcs/gradient.py
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/optimizers/pytorch/nncg.py
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/config.py
- https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/callbacks.py
