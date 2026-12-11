# tspeterkim/flash-attention-minimal — FlashAttention 순전파 CUDA 100줄

## 개요
논문 표기 그대로 짠 FA1 순전파: Br=Bc=32, Q/K/V/S 타일을 smem에 두고 m(행 최대)·l(행 합)을 온라인으로 갱신한다. FP32이고 스레드 1개가 출력 행 1개를 맡으며 역전파는 없다. 원리 학습용.

## 속도 주장
| 대상 | 값 | 기준 | 조건 |
|---|---|---|---|
| 어텐션 순전파 Self CUDA time | 3.908 ms | 수동 구현 52.545 ms | T4, bench.py 기본 크기 |

README에 따르면 긴 시퀀스·큰 블록에서는 행당 스레드 내적이 느려 오히려 뒤진다.

## 기법
### 1. 온라인 softmax 타일링 (online-softmax-flash-tiling)
```
row_m_new = max(row_m_prev, row_m);
row_l_new = exp(row_m_prev - row_m_new)*row_l_prev + exp(row_m - row_m_new)*row_l;
O = (1/row_l_new) * (row_l_prev*exp(row_m_prev-row_m_new)*O + exp(row_m-row_m_new)*PV);
```
N×N 점수 행렬을 HBM에 만들지 않는다.

## 반면교사
- FA1 루프 순서(바깥 K/V, 안쪽 Q)라서 바깥 반복마다 O·m·l을 HBM에서 읽고 다시 쓴다. FA2는 Q를 바깥 루프로 두어 O를 레지스터에 끝까지 둔다.
- 텐서코어를 쓰지 않는다(별도 브랜치에 있음).

## 검증·측정
bench.py에서 `torch.allclose(minimal_result, manual_result, rtol=0, atol=1e-02)` 후 torch.autograd.profiler로 시간을 비교한다.

근거: https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/flash.cu
