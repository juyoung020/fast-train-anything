# 입력 설정 해시 키로 비싼 중간 결과를 디스크(pickle)에 캐시, 버전 문자열로 무효화 (`persistent-disk-result-cache`)

- 분류: `data-pipeline`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 불변 객체 메서드 결과를 메모리/디스크 캐시(인자 해시 키) / 입력 설정 해시 키로 비싼 중간 결과를 디스크(pickle)에 캐시, 버전 문자열로 무효화

## 사례

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- 근거: [adsg_core/optimization/assign_enc/matrix.py · MatrixGenSettings.get_cache_key](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/matrix.py), [adsg_core/optimization/assign_enc/cache.py · get_cache_path](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/cache.py), [adsg_core/func_cache.py · cached_function](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/func_cache.py)
- 학습에 쓰는 법: 환경 전처리(테이블·인코딩·메시) 결과를 설정 해시로 디스크 캐시해 재시작마다 다시 만들지 않는다.
- 함정: Python hash()는 세션마다 무작위라 pickle+md5로 세션 간 고정 키를 만든다(더 느려서 lru_cache를 위에 한 겹 더 씌움)

```
cache_version = '2'  # Increment this if all existing caches should be invalidated
return hashlib.md5(cache_str.encode('utf-8')).hexdigest()
```

### [pymor/pymor](../../analyses/pymor__pymor.md)

- 근거: [src/pymor/core/cache.py · CacheableObject / cached / DiskRegion](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/core/cache.py)
- 학습에 쓰는 법: 같은 파라미터의 고충실 해를 디스크에 캐시해 재학습·재실험 때 재계산을 없앤다.
- 함정: 반환값이 인자와 불변 상태에만 의존해야 함(ImmutableObject 전제) - 내부 가변 상태가 있으면 잘못된 캐시

