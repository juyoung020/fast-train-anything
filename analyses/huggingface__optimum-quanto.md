# huggingface/optimum-quanto

## 개요
텐서 서브클래스 양자화 백엔드(int2/4/8·float8). 장치별 확장(CUDA·MPS·XPU·HIP)을 JIT 빌드. 유지보수 모드 — README 가 torchao·bitsandbytes 권장. relevance partial.

## 속도 주장
없음.

## 기법
- HQQ(`tensor/optimizers/hqq_optimizer.py`): 데이터 없이 영점을 lp(p=0.7) 축소 연산자로 20회 교대 갱신, β 를 1.01배씩. 매 반복 `float(mean)` 호스트 동기화는 반면교사.
- JIT 확장 캐시(`library/extensions/extension.py`): 빌드 디렉터리에 torch 버전 기록, 다를 때만 재빌드.
- Marlin·AWQ 커널 사본 + GPU 재배열(`gptq_marlin_repack.cu`).

## 학습에 쓰는 법
커스텀 커널은 버전 키 디스크 캐시로 재컴파일 회피. 보정 데이터 없는 빠른 저비트화가 필요하면 HQQ.

## 반면교사
반복 루프 안 `float(tensor.mean())`, 바이트당 스레드 1개 unpack 커널.

## 출처
- https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/tensor/optimizers/hqq_optimizer.py
- https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/library/extensions/extension.py
