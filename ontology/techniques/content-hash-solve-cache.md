# 비싼 계산(코드 셀 실행·Sass 컴파일·노트북 필터) 결과를 입력 내용 해시와 함께 저장하고, 해시가 같으면 재계산 없이 저장본 사용 (`content-hash-solve-cache`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `wallclock-eval-cost`
- 사용 저장소: 3개

다른 이름: 비싼 계산(코드 셀 실행·Sass 컴파일·노트북 필터) 결과를 입력 내용 해시와 함께 저장하고, 해시가 같으면 재계산 없이 저장본 사용 - 해시 전 줄끝을 LF 로 정규화해 OS 간 일치 / 수렴 스윕의 각 풀이를 문제 내용 해시+파라미터 키로 JSON 캐시, 스키마 버전 불일치·손상 시 조용히 재생성 / 입력 dict 체크섬을 파일명으로 결과를 pickle 캐시

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/utils/caching.py · cached_operation](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/utils/caching.py)
- 학습에 쓰는 법: 같은 설정의 비싼 전처리·학습 결과를 입력 해시로 캐시해 재실행을 건너뛴다.
- 함정: pickle 형식은 버전 간 호환 위험

```
checksum = _caching_checksum(inputs_dict)
filename = "%s/%s_%s.dat" % (data_dir, desc, checksum)
```

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- 근거: [pterasoftware/_convergence_cache.py · SOLVE_CACHE_VERSION / solve_cache_key / load_solve_cache](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_convergence_cache.py)
- 학습에 쓰는 법: 하이퍼파라미터·메시 스윕 결과는 내용 해시 키로 캐시해 반복 실행 비용 제거.
- 함정: 값을 바꾸는 버그 수정 시에도 캐시 버전을 올려야 함

```
# ... also when a fix changes the value a given key should
# map to, which would otherwise leave incorrect entries readable under their original keys.
SOLVE_CACHE_VERSION = 10
```

### [quarto-dev/quarto-cli](../../analyses/quarto-dev__quarto-cli.md)

- 근거: [src/command/render/freeze.ts · freezeExecuteResult / defrostExecuteResult / freezeInputHash](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/command/render/freeze.ts), [src/core/sass/cache.ts · SassCache.getFromHash / getOrSet](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/sass/cache.ts), [src/core/jupyter/filtered-notebook-cache.ts · filteredNotebookFromCache (notebookInvalidation)](https://github.com/quarto-dev/quarto-cli/blob/3884a5a2af5e4e485c86ae6536ea93ac3cd06246/src/core/jupyter/filtered-notebook-cache.ts)
- 학습에 쓰는 법: 데이터 전처리 산출물(토큰화·정규화·특징 추출)을 원본·설정 해시로 키잉해 같은 입력이면 재사용 - 줄끝·직렬화 정규화 후 해시
- 함정: 해시는 입력 파일 내용만 봄 - 외부 데이터·패키지 버전이 바뀌어도 동결 결과를 그대로 씀(추정 - 코드상 입력 파일만 해시)
- 함정: SassCache 는 키·해시 형식(32자 md5) 검증 후 불일치면 무효화

```
// use frozen version for force or equivalent source hash
if (force || hash === freezeInputHash(source)) {
...
return md5HashSync(format(readTextFileSync(input), LF));
```

