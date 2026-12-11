# PINNeAPPle-Labs/PINNeAPPle 분석

## 개요
PyTorch 기반 대형 Physics AI 툴킷(PINN, 신경 연산자, 기하, 솔버, 데이터, UQ). 학습 고속화와 직접 닿는 부분은 `pinneapple_neural/trainer`(PINN 학습 기법 모음), `pinneapple_core/native`(C ABI 커널), `benchmarks`(측정 방법). relevance: core.

## 속도 주장
| 주장 | 조건 | 출처 |
|---|---|---|
| heat_step_2d 15.7× (C vs NumPy, 쌍별 비율 중앙값) | 129², 50 스텝, Apple arm64, 범위 1.4–99.3× | benchmarks/_out/native_backend.md |
| jacobi_2d 5.6× | 513², 200 반복, 범위 4.0–8.2× | 같음 |
| laplacian_2d 3.1× / 5.8× | 129² / 513², 비트 일치 | 같음 |
| Burgers SSBroyden 543 s, 손실 2.76e-6 vs BFGS 22622 s, 4.25e-5 | 5081 파라미터, 축소 예산 | benchmarks/_out/ssqn_paper_benchmarks.json |

## 기법
### 자가 스케일 준뉴턴 (self-scaled-quasi-newton)
- `self_scaled_qn.py`: Urban et al. JCP 2025 식 그대로. `s·H⁻¹s = -α s·g`로 역행렬 없이 계산, tau/phi가 비유한이면 그 스텝만 BFGS로 후퇴. strong-Wolfe는 torch 내장 `_strong_wolfe` 재사용.
- 함정: 밀집 H(n²) → 수천 파라미터 전용. 같은 결과 파일에서 rel_l2는 개선 없음.

### RAR 적응 배치점 (residual-adaptive-resampling)
- `AdaptiveCollocationSampler._resample`: `p = α r²/Σr² + (1-α)/N`, 잔차 표집과 나머지에서 균등 표집을 합침.

### 손실 균형 (relative-loss-balancing)
- `loss_balancer.py`: ReLoBRaLo(역전파 추가 없음), SoftAdapt, 증강 라그랑주, PCGrad, InverseDirichlet, LRAnnealing, AutoBalancer. `multiadam.py`: 손실 항별 (m, v).
- 함정: ReLoBRaLo가 손실별 `.item()` → 동기화.

### 인과 가중 / 시간 진행 / 다회 L-BFGS
- `causal.py` `w_k = exp(-ε Σ_{j<k} L_j)`; `time_marching.py` 창별 순차 학습; `lbfgs_finetune.py` 라운드마다 재표집. 주석에 "600회 대배치 L-BFGS가 history_size=50 버퍼로 며칠 스래싱" 사례.

### C ABI 네이티브 커널 (native-c-abi-kernels-numpy-reference)
- `pinneapple_core/native/csrc/kernels.c` + 헤더 `pinneapple_native.h`(`pp_abi_version`, `pp_ops`, `pp_call`). `cc -O3 -fno-fast-math`로 빌드해 사용자 캐시에 해시 경로로 저장, ABI 불일치 거부, 컴파일러 없으면 NumPy로 후퇴하고 이유 표시.

### 교차 쌍 시간 측정 (interleaved-ab-measurement)
- `benchmarks/native_backend.py` `_pairs`: 순서를 번갈아 바꾸며 연달아 측정, 쌍별 비율의 중앙값과 범위. 블록 측정은 같은 기계에서 속도비가 4배 흔들렸다고 기록.

### 장치별 AMP (amp-dtype-per-device)
- `trainer.py` `amp_settings`: cuda=fp16+GradScaler, cpu=bf16, mps=끔.

## 검증·측정
- 네이티브 vs NumPy 최대 절대 차이 열, 제조해 절단오차 확인. 테스트 파일 972개.

## 반면교사
- 손실↓ ≠ 오차↓ (SSQN 결과). 블록 단위 A/B 측정. 고정 배치 장기 L-BFGS.

## 출처
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/self_scaled_qn.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/collocation.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/loss_balancer.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/lbfgs_finetune.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/trainer.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_core/native/csrc/kernels.c
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/native_backend.py
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/_out/native_backend.md
- https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/benchmarks/_out/ssqn_paper_benchmarks.json
