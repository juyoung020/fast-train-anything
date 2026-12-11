# 엔티티 훅 중 본문이 비어 있는 함수(바이트코드 비교)는 등록에서 빼 호출 오버헤드 제거 (`skip-trivial-hooks`)

- 분류: `training-loop`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- 근거: [dm_control/composer/environment.py · _callable_is_trivial / _EnvironmentHooks.refresh_entity_hooks](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/environment.py)
- 학습에 쓰는 법: 플러그인·콜백 구조 환경에서 기본 no-op 콜백을 미리 걸러 스텝당 호출 수 감소
- 함정: 파이썬 버전마다 빈 함수 바이트코드가 달라 비교 상수를 런타임에 만들어 둠

```
def _callable_is_trivial(f):
    return (f.__code__.co_code == _EMPTY_CODE or
            f.__code__.co_code == _EMPTY_WITH_DOCSTRING_CODE)
# Ignore any hook that is a no-op to avoid function call overhead.
```

