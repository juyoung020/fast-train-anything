# 파생 속성 값을 (소유자, 데이터, 버전) 캐시로 객체에 붙여두고, 하위 속성이 바뀔 때 속성 전역 버전만 올려 다음 조회 때 버전 불일치면 재계산 (`version-stamped-derived-cache`)

- 분류: `postprocessing-reduction`
- 병목: `algorithmic-complexity`, `python-overhead`
- 사용 저장소: 1개

다른 이름: 파생 속성 값을 (소유자, 데이터, 버전) 캐시로 객체에 붙여두고, 하위 속성이 바뀔 때 속성 전역 버전만 올려 다음 조회 때 버전 불일치면 재계산 - 개별 무효화 순회 없음

## 사례

### [gaphor/gaphor](../../analyses/gaphor__gaphor.md)

- 근거: [gaphor/core/modeling/properties.py · unioncache / derived.get / derived._update (self.version += 1)](https://github.com/gaphor/gaphor/blob/73a61ff50d37201d329e1dbb96b18d2a621bde20/gaphor/core/modeling/properties.py)
- 학습에 쓰는 법: 정규화 통계·관측 파생값처럼 원천이 가끔 바뀌는 값은 전역 버전 카운터로 지연 무효화
- 함정: 버전이 속성 단위 전역이라 한 객체 변경이 모든 객체의 캐시를 무효화(과무효화)
- 함정: subsets 가 없으면 캐시 없이 매번 재계산

```
uc = getattr(obj, self._name)
if uc.version != self.version:
    uc = self._update(obj)
```

