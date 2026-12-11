# Infatoshi/cuda-course — freeCodeCamp CUDA 강좌 자료

## 개요
12시간 입문 강좌 자료: C/C++ 복습 → 첫 커널 → 프로파일링(nsys/ncu) → atomics → streams → cuBLAS·cuBLASLt·cuDNN → 빠른 matmul(siboehm 블로그로 연결) → Triton → PyTorch 확장. 고급 요령은 적어 이 영역에서는 partial이다.

## 기법
1. 계층 프로파일링 (layered-profiling): nsys로 시스템 타임라인과 핫 커널을 먼저 찾고, ncu로 그 커널만 분석한다. nsys stats/analyze로 sqlite를 요약하고, `#pragma unroll` 효과는 PTX 파일에서 확인한다. nvprof는 폐기되었다.
2. 스트림 겹치기 (side-streams): 비동기 복사와 커널을 여러 스트림에 나누고 이벤트로 의존을 건다.

## 반면교사
cuBLASLt 비교 코드는 워밍업 없이 한 번만 잰다(첫 호출의 핸들·워크스페이스 비용이 섞인다).

근거: https://github.com/Infatoshi/cuda-course/blob/79681bfd003d403170dd93c0436c6f2a45cb390f/
