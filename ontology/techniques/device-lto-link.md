# -dlto + nvJitLink로 장치 코드 전체 링크 타임 최적화 (`device-lto-link`)

- 분류: `jit-compilation`
- 병목: `instruction-throughput`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/cuda_exec.cpp · compileCode (OptMode::LTO, NVJITLINK_INPUT_LTOIR)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- 학습에 쓰는 법: 여러 번역 단위에 나뉜 장치 함수가 메가커널 안에서 인라인되도록
- 함정: 링크 시간 증가, 디버그 모드에선 -G로만 최적화 끔

```
if (opt_mode == CompileConfig::OptMode::LTO) {
  compile_flags.push_back("-dlto");
  linker_flags.push_back("-lto");
}
```

