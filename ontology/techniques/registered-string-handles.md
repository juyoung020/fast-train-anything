# 반복되는 범위 이름을 한 번 등록해 핸들로 재사용(매 호출 문자열 복사 제거), 도메인으로 라이브러리별 분리 (`registered-string-handles`)

- 분류: `diagnose`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [NVIDIA/NVTX](../../analyses/NVIDIA__NVTX.md)

- 근거: [c/include/nvtx3/nvtx3.hpp · nvtx3::registered_string::get, nvtx3::domain::get, scoped_range_in](https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtx3.hpp)
- 학습에 쓰는 법: 매 스텝 수천 번 부르는 범위는 등록 문자열로 계측 왜곡을 줄인다
- 함정: unique_range(겹치는 비중첩 범위)는 추가 오버헤드

```
// message를 쓰면 매번 문자열 전체 복사 — 성능 민감 코드에서 부담
// registered_string::get<tag>() 로 한 번 등록, 이후 값싼 핸들 사용
nvtx3::scoped_range r{"some_function"};   // RAII 범위
```

