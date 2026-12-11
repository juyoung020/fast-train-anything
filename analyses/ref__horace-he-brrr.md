# 참고 문서: Making Deep Learning Go Brrrr From First Principles (Horace He)

출처: https://horace.io/brrr_intro.html

## 요점
- 시간은 세 영역 중 하나에 쓰인다: 연산(compute), 메모리 이동(memory), 오버헤드(overhead). 어느 영역인지부터 판단한다.
- A100 숫자: 텐서코어 312 TFLOPS, 행렬곱이 아닌 연산 19.5 TFLOPS, HBM 1.5 TB/s. 원소 하나를 읽는 동안 연산 약 50회를 해야 연산 묶임이 된다.
- 융합: `x.cos().cos()` 를 따로 실행하면 전역 메모리 왕복이 4회, 융합하면 2회가 되어 약 2배 빠르다. 점별 연산 체인은 융합만으로 빨라진다.
- BERT에서 행렬곱이 아닌 연산은 FLOP의 0.2 %이지만 처리량이 250~700배 낮아 시간을 크게 차지한다.
- 마이크로벤치: 원소당 곱셈이 약 64회가 될 때까지 시간이 평평하다(메모리 묶임). 최고 9.75 TFLOPS.
- 오버헤드: 파이썬 덧셈은 초당 3200만 회, 작은 텐서의 PyTorch 연산은 초당 약 28만 회. GPU가 CPU 큐를 따라잡으면 공회전한다. 진단은 배치를 키웠을 때 시간이 선형으로 늘지 않으면 오버헤드 묶임으로 본다. 처방은 CUDA Graphs·torch.compile·스크립팅.
- 진단 지표: 최고 FLOPS 대비 %, 오버헤드는 플레임그래프로 본다.

## 연결된 기법
- elementwise-chain-fusion → gpu-mode__lectures.yaml
- roofline-analysis → jax-ml__scaling-book.yaml
