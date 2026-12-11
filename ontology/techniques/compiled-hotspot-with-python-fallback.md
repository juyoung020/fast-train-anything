# 핫 함수는 Cython(C++) 판과 순수 파이썬 판을 같은 이름표로 등록, 자동 선택 (`compiled-hotspot-with-python-fallback`)

- 분류: `codegen`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- 근거: [pymoo/functions/__init__.py · get_functions / FunctionLoader.load](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/__init__.py), [pymoo/functions/compiled/non_dominated_sorting.pyx · c_fast_non_dominated_sort](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/functions/compiled/non_dominated_sorting.pyx)
- 학습에 쓰는 법: 학습 환경의 핫 함수(보상·충돌)를 네이티브 판과 참조 파이썬 판 둘 다 두고 같은 키로 선택, 참조 판으로 동치 검사.
- 함정: 컴파일 판이 없으면 느린 파이썬으로 조용히 떨어짐 → 경고(warnings.warn)로 알리고 끌 수 있게

```
"fast_non_dominated_sort": {
    "python": fast_non_dominated_sort,
    "cython": "pymoo.functions.compiled.non_dominated_sorting",
},
if mode == "auto": mode = "cython" if self.is_compiled else "python"
```

