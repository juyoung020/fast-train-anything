# IST-DASLab/sparsegpt

## 개요
SparseGPT(재학습 없는 one-shot 가지치기) 논문 재현 코드. 핵심은 `sparsegpt.py` 150줄: 층 입력 X 로 H=2XXᵀ/n 을 모으고, 역 Hessian 의 상삼각 Cholesky 인자를 써서 열을 왼쪽부터 하나씩 가지치기(+양자화)하며 오차를 오른쪽 열로 밀어낸다. GPTQ 와 같은 뼈대.

## 속도 주장
저장소가 속도 수치를 내지 않음(정확도 중심).

## 기법
### 1. OBS 오차 보정 + 블록 지연 갱신 (`fasterprune`)
```python
H = cholesky(H); H = cholesky_inverse(H); H = cholesky(H, upper=True)
err1 = (w - q) / d
W1[:, i:] -= err1[:,None] @ Hinv1[i, i:][None]   # 블록 안: rank-1
W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]              # 블록 끝: GEMM 한 번
```
- 128열 블록 안에서는 rank-1 갱신, 블록 밖 열은 블록 끝에 GEMM 한 번 — 메모리 대역 병목인 rank-1 갱신을 연산 밀도 높은 GEMM 으로 바꾸는 요령.
- 감쇠: 평균 대각의 1%를 더함. 죽은 입력(대각 0) 처리. TF32 끔.

### 2. 마스크 선택
- 비구조: 블록마다 점수 w²/[H⁻¹]²ᵢᵢ 정렬 후 하위 비율.
- n:m: m열마다 topk(작은 쪽 n개) → 2:4 희소 텐서코어용.

### 3. 층 단위 순차 보정 (`opt_sequential`)
Catcher 로 첫 층 입력을 GPU 버퍼에 받고, 층 하나만 GPU 로 올려 hook 으로 H 를 모은 뒤 압축 → 압축된 층으로 다시 순전파해 다음 층 입력 생성 → 층은 CPU 로. `inps, outs = outs, inps` 로 버퍼 2개만 재사용.

## 학습에 쓰는 법
- 학습 끝난 정책망을 배포용으로 희소·저비트화할 때 보정 샘플(롤아웃 관측 몇 백 개)만으로 층별 최소제곱 오차 최소화.
- 2:4 를 고르면 Ampere+ 희소 텐서코어 가속(별도 커널 필요).

## 검증·측정
- 혼잡도(WikiText2·PTB·C4) 비교, DEBUG 모드 층 출력 오차 출력.

## 반면교사
- 크기 기준 가지치기(GMP)는 기준선으로만. 압축 전 출력으로 다음 층을 보정하면 오차가 누적된다.

## 출처
- https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/sparsegpt.py
- https://github.com/IST-DASLab/sparsegpt/blob/147d2159dc4f3e9f73e47b32c04d7b3708f44436/opt.py
