# 프로세스 풀 작업자 초기화(initializer)에서 무거운 린터 객체를 dill 로 한 번만 역직렬화해 전역에 두고, 작업 단위(파일)에는 경로만 보냄 (`worker-initializer-state-ship`)

- 분류: `cpu-parallel`
- 병목: `python-overhead`, `serialization`
- 사용 저장소: 1개

다른 이름: 프로세스 풀 작업자 초기화(initializer)에서 무거운 린터 객체를 dill 로 한 번만 역직렬화해 전역에 두고, 작업 단위(파일)에는 경로만 보냄 - 결과는 메시지·통계·map 데이터만 돌려받아 부모에서 checker 별 reduce

## 사례

### [pylint-dev/pylint](../../analyses/pylint-dev__pylint.md)

- 근거: [pylint/lint/parallel.py · _worker_initialize / _worker_check_single_file / check_parallel (ProcessPoolExecutor(initializer=..., initargs=(dill.dumps(linter),)))](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/parallel.py), [pylint/lint/parallel.py · _merge_mapreduce_data (checker.reduce_map_data)](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/parallel.py)
- 학습에 쓰는 법: 롤아웃·평가 작업자에 정책·환경 설정을 initializer 로 한 번만 보내고 작업마다는 시드·인덱스만 전달, 결과는 작은 통계로 받아 부모에서 병합
- 함정: 파일 단위로 나눠지므로 파일 간 분석(중복 코드 등)은 get_map_data/reduce_map_data 를 구현해야 병렬에서도 맞음
- 함정: 작업자에서 동적 플러그인을 다시 로드해야 함(_deregister_checkers 후 load_plugin_modules)

```
with ProcessPoolExecutor(
    max_workers=jobs, initializer=initializer, initargs=(dill.dumps(linter),)
) as executor:
    ...
    ) in executor.map(_worker_check_single_file, files):
```

