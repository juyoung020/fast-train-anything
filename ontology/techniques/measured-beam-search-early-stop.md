# 커널 최적화 동작(upcast·local·TC·padto) 후보를 프로세스 풀에서 병렬 컴파일(10초 타임아웃·uop 3000 상한) (`measured-beam-search-early-stop`)

- 분류: `autotuning`
- 병목: `developer-time`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 커널 최적화 동작(upcast·local·TC·padto) 후보를 프로세스 풀에서 병렬 컴파일(10초 타임아웃·uop 3000 상한), 현재 최선의 3배를 넘으면 측정 중단, 연산량이 최소의 1000배인 후보 제거, 개선이 0.01µs 미만이면 종료

## 사례

### [tinygrad/tinygrad](../../analyses/tinygrad__tinygrad.md)

- 근거: [tinygrad/codegen/opt/search.py · beam_search / _time_program / _try_compile](https://github.com/tinygrad/tinygrad/blob/2fd7d3f80f6e58c9a7c04510e8c499c2cb12305d/tinygrad/codegen/opt/search.py)
- 학습에 쓰는 법: 직접 짠 시뮬·학습 커널 자동 튜닝에 병렬 컴파일 + 조기 중단 + 동일 바이너리 제거 + 캐시를 그대로 적용
- 함정: 같은 바이너리(lib)가 나온 후보는 seen_libs 로 중복 측정 안 함
- 함정: 동적 변수는 범위 중간값으로 측정 — 실제 분포와 다르면 최적이 아님
- 함정: BEAM 은 첫 실행이 매우 느림 — 디스크 캐시 키(ast·장치·폭)로 재사용

```
for i, proc in ((map if pool is None else pool.imap_unordered)(_try_compile, enumerate(candidates))):
  if least_compute_ops*1000 < this_compute_ops: continue
  tms = _time_program(prg, var_vals, args, early_stop=beam[0][1]*3,
                      clear_l2=hasattr(dev, 'invalidate_caches'), ...)
exiting = len(opts) == 0 or (opts[0][1] < min_progress) or ((beam[0][1]-opts[0][1]) < min_progress)
if CACHELEVEL >= 1: diskcache_put("beam_search", key, beam[0][0].applied_opts)
```

