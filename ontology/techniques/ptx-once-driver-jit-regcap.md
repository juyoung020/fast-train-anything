# PTX 는 한 번만 만들고 드라이버 JIT 옵션(CU_JIT_MAX_REGISTERS)만 바꿔 레지스터 상한별 모듈 로드 (`ptx-once-driver-jit-regcap`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개

## 사례

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/tests/cuda_rt.py · cuModuleLoadDataEx + CU_JIT_MAX_REGISTERS](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/tests/cuda_rt.py)
- 학습에 쓰는 법: 레지스터 상한·점유율 스윕을 매 값마다 NVRTC 재컴파일 없이 빠르게 돌린다.
- 함정: 추정: 드라이버 JIT 결과는 PTX→SASS 단계라 NVRTC 재컴파일보다 짧다

