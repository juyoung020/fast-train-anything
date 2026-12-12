# 하드웨어 명령어(SIMD·가속기)를 의미가 같은 작은 프로시저로 정의하고 (`user-defined-instruction-replace`)

- 분류: `simd-intrinsics`
- 병목: `compute-bound`, `developer-time`
- 사용 저장소: 1개

다른 이름: 하드웨어 명령어(SIMD·가속기)를 의미가 같은 작은 프로시저로 정의하고, 코드 블록을 메모리 종류까지 맞춰 그 명령어 호출로 치환(replace_all, mem_aware)

## 사례

### [exo-lang/exo](../../analyses/exo-lang__exo.md)

- 근거: [src/exo/stdlib/scheduling.py · replace_all / call_site_mem_aware_replace](https://github.com/exo-lang/exo/blob/defe17283d15553ca9d6ad70b2e9f4c22ff36ce2/src/exo/stdlib/scheduling.py)
- 학습에 쓰는 법: 새 SIMD 확장·가속기 명령어를 컴파일러 수정 없이 커널에 쓰기
- 함정: 치환 대상 블록 모양이 명령어 정의와 정확히 일치해야 함

