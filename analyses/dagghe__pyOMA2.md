# dagghe/pyOMA2

## 개요
운용 모달 해석(FDD, SSI-cov/dat, pLSCF) 파이썬. 성능 목적 저장소는 아니지만 차수 스윕 선형대수 재사용 기법 하나가 값지다.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 없음 | - | SSI_fast 는 "computationally more efficient" 서술만 |

## 기법
1. **QR 한 번, 차수별 앞블록 재사용** — `functions/ssi.py::SSI_fast`. 기본 `SSI`는 차수마다 `pinv(Obs[...])`, fast 판은 `Q,R=qr(Oup)`, `S=QᵀOdw` 후 `A_n = R[:n,:n]^{-1} S[:n,:n]`.
2. **R만 계산하는 QR 압축** — `build_hank` 'dat' 방법 `np.linalg.qr(Ys.T, mode="r")`.

## 검증·측정
- pytest. 성능 측정 없음.

## 반면교사
- 차수 스윕에서 매번 pinv(`SSI`) — 분해 재사용 가능한 구조를 놓침.

## 출처
- https://github.com/dagghe/pyOMA2/blob/8aad6c402dd2220daaff5d498498a2f5beded314/src/pyoma2/functions/ssi.py
