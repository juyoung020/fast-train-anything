# 튜닝 결과(작업 해시→최선 스케줄 trace)를 JSON DB 에 쌓아 재컴파일 시 재사용 (`persistent-disk-result-cache`)

- 분류: `data-pipeline`
- 병목: `developer-time`, `preprocessing-cost`, `recompilation`, `wallclock-eval-cost`
- 사용 저장소: 5개

다른 이름: 1,600개 익형 보간 결과를 pickle 로 캐시 / 불변 객체 메서드 결과를 메모리/디스크 캐시(인자 해시 키) / 빌더 전술(tactic) 측정 결과 타이밍 캐시 파일로 재빌드 시간 단축 / 입력 설정 해시 키로 비싼 중간 결과를 디스크(pickle)에 캐시, 버전 문자열로 무효화 / 튜닝 결과(작업 해시→최선 스케줄 trace)를 JSON DB 에 쌓아 재컴파일 시 재사용

## 사례

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- 근거: [samples/trtexecCommon/sampleOptions.cpp · --timingCacheFile / --builderOptimizationLevel](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleOptions.cpp)
- 학습에 쓰는 법: 학습 중 주기적 엔진 재빌드(평가용)에서 타이밍 캐시를 재사용
- 함정: 다른 GPU·TensorRT 버전 캐시는 무효

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- 근거: [pyRunDbM/airfoil_io.py · load_airfoil_database_from_files (pickle_file_path = airfoil_pydb.pkl)](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/pyRunDbM/airfoil_io.py)
- 학습에 쓰는 법: 데이터 전처리 결과를 디스크 캐시로 두되, 상주 프로세스에서 한 번만 읽어야 효과가 큼
- 함정: 평가마다 새 파이썬 프로세스가 1,600개 DB 전체를 읽고 12개만 골라 씀 — 캐시가 있어도 매번 로드

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [src/s_tir/meta_schedule/database/json_database.cc · JSONDatabase](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/database/json_database.cc), [src/s_tir/meta_schedule/database/ordered_union_database.cc · OrderedUnionDatabase](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/database/ordered_union_database.cc)
- 학습에 쓰는 법: 커널 튜닝 결과를 장비·모양 키로 저장해 학습 재시작 때 다시 튜닝하지 않는다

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

