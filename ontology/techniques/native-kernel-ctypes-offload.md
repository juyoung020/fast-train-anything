# 핫 루프(UVLM·보 솔버)는 C++/Fortran 공유 라이브러리, 파이썬은 ctypes 로 조립만 (`native-kernel-ctypes-offload`)

- 분류: `cpu-parallel`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- 근거: [sharpy/aero/utils/uvlmlib.py · UvlmLib = ct_utils.import_ctypes_lib(..., 'libuvlm'); VMopts.NumCores](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/aero/utils/uvlmlib.py), [.gitmodules · lib/UVLM, lib/xbeam 서브모듈](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/.gitmodules)
- 학습에 쓰는 법: 파이썬 학습 환경에서 공력·구조 스텝만 네이티브 라이브러리로 빼고 코어 수 옵션을 넘겨 스텝 비용을 줄인다.
- 함정: ctypes 구조체 정의와 C++ 쪽 구조체가 어긋나면 조용히 틀린 값 — 버전 고정 필요

```
UvlmLib = ct_utils.import_ctypes_lib(SharpyDir + '/lib/UVLM/lib', 'libuvlm')
self.NumCores = ct.c_uint(options['num_cores'])
```

