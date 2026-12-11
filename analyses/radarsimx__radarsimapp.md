# radarsimx/radarsimapp (relevance: none)
Electron GUI, 시뮬 엔진은 닫힌 radarsimc 바이너리(koffi FFI). 앱 쪽 기법은 `bridge.ts::callAsync`(libuv 작업 스레드로 네이티브 호출)와 `dsp.ts::makeYielder`(10 ms 협력적 양보), 순수 JS 기수-2 FFT 정도.
학습 고속화 재료는 거의 없음. 단위 테스트는 `test/unit/*.test.mts`.
출처: https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/bridge.ts , https://github.com/radarsimx/radarsimapp/blob/58b5cc357e8d0af581f96123752c86e0c2ad299f/dsp.ts
