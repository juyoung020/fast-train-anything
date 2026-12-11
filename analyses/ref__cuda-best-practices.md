# 참고 문서: CUDA C++ Best Practices Guide (NVIDIA)

출처: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/

## 요점(문서의 우선순위 표기 그대로)
- 높음
  - 먼저 프로파일로 핫스팟을 찾는다(APOD: Assess → Parallelize → Optimize → Deploy).
  - 호스트↔디바이스 전송을 최소화한다. 중간 데이터는 디바이스에 둔다. 전송이 없어도 되는 작은 커널은 CPU보다 느려도 GPU에서 돌린다.
  - 전역 메모리를 병합한다. 워프의 접근은 32바이트 트랜잭션으로 묶인다.
  - 유효 대역폭 = (읽은 바이트 + 쓴 바이트) / 1e9 / 시간.
  - 워프 안 분기를 피한다.
- 공유 메모리: 뱅크 32개 × 4 B. 같은 뱅크의 다른 주소는 직렬화되고, 같은 주소는 브로드캐스트된다. 해결법은 패딩(+1 열)이다.
- pinned 메모리는 전송이 빠르지만 과다 사용하면 시스템 성능이 떨어진다. 겹치기에는 cudaMemcpyAsync + 기본이 아닌 스트림이 필요하다.
- 중간
  - 블록당 스레드는 32의 배수, 최소 64, 시작점은 128~256. 블록 수 > SM 수.
  - 레지스터 제한은 `__launch_bounds__` / `-maxrregcount` 로 하고, `--ptxas-options=-v` 로 확인한다.
  - 빠른 수학: `__expf`·`__sinf`·`__fdividef`·`rsqrtf`·`sinpi`·`exp2`. `-use_fast_math` 는 비정규수를 0으로 만든다.
- 낮음: 리터럴은 `1.0f`, 2의 거듭제곱 나눗셈은 시프트·마스크, 루프 카운터는 부호 있는 정수(최적화 여지).

## 연결된 기법
- coalesced-thread-mapping, effective-bandwidth-metric, measure-warmup-batch-sync → leimao__CUDA-GEMM-Optimization.yaml
- pinned-host-staging, compute-io-overlap-async → NVIDIA__accelerated-computing-hub.yaml
