# Cython 경계검사·음수인덱스·0나눗셈 검사 끄기 + C++ vector (`cython-unchecked-indexing`)

- 분류: `codegen`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/functions/compiled/non_dominated_sorting.pyx · 파일 머리 지시자](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/compiled/non_dominated_sorting.pyx)
- 학습에 쓰는 법: 네이티브 확장으로 옮길 때 검사 끄기는 참조 구현 대조 테스트와 짝지어 쓴다.
- 함정: 경계검사를 끄면 범위 밖 접근이 조용한 메모리 오류가 됨 — 파이썬 판과 대조 테스트 필요

```
# distutils: language = c++
# cython: language_level=2, boundscheck=False, wraparound=False, cdivision=True
from libcpp.vector cimport vector
```

