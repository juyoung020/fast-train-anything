# 참고 문서: CUDA C++ Programming Guide — 성능 관련 절 지도

출처: https://docs.nvidia.com/cuda/cuda-c-programming-guide/ (2026년 재구성판 절 번호)

## 레지스터·메모리 수준 요령이 있는 절
- 4.11 Asynchronous Barriers: `cuda::barrier` / mbarrier. arrive와 wait를 분리하고 트랜잭션 바이트 수를 센다. TMA 생산자/소비자의 바탕.
- 4.12 Pipelines: `cuda::pipeline` 의 producer_acquire/commit, consumer_wait/release. 다단 비동기 복사 링.
- 4.13 Asynchronous Data Copies: `cp.async`(LDGSTS, 레지스터를 거치지 않고 전역→smem), TMA(cp.async.bulk.tensor).
- 4.15 L2 Cache Control: access policy window(persisting), `cudaLimitPersistingL2CacheSize`. 자주 쓰는 버퍼를 L2에 고정한다.
- 4.2 CUDA Graphs: 많은 작은 커널 실행을 그래프 한 번의 실행으로 바꿔 런치·CPU 오버헤드와 GPU 공회전을 줄인다.

## 연결된 기법
- multistage-async-copy-pipeline → Bruce-Lee-LY__cuda_hgemm.yaml (URL 근거)
- warp-specialized-producer-consumer → pranjalssh__fast.cu.yaml, gau-nernst__learn-cuda.yaml
