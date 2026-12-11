# InternLM/lmdeploy — TurboMind 서빙 엔진

## 개요
C++ TurboMind(커널 직접 작성) + PyTorch 엔진. 어텐션 커널 하나가 여러 MMA 형태(16816·1688·884·81616·SIMT)와 sm70/sm80 메인루프를 템플릿으로 고른다.

## 기법
1. **온라인 KV 양자화** — `attention/quantization.h` warp_stats: 워프 셔플 min/max → scale=(max-min)/(2^b-1), 영점은 정수 반올림 선택. 역양자화는 `__byte_perm(src, 0x64000000, 0x7170)` 후 1024 빼기(fp16), fp32 는 0x47 매직, int4 는 lop3.
2. **split 디코드** — `cta_map.h` grid z = split_cnt*h_cta_cnt, `reduce.h` 로 병합.
3. **GEMM 디스패치 캐시** — `gemm/dispatch_cache.cu`: GemmDesc → 최적 설정 맵, Export/Import 로 파일화.
4. **신호 스레드** — `engine/gateway.cc`: 요청 큐는 DP rank 별, 파이썬 콜백은 signal_buffer_.take_all 로 묶어 전용 스레드에서.

## 학습에 쓰는 법
- 자동 튜닝 결과 파일 캐시, 콜백·로그는 묶어서 별도 스레드.

## 출처
- https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/quantization.h
- https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/cta_map.h
- https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/gemm/dispatch_cache.cu
- https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/engine/gateway.cc
