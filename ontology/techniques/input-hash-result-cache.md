# 입력 dict 체크섬을 파일명으로 결과를 pickle 캐시 (`input-hash-result-cache`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- 근거: [smt/utils/caching.py · cached_operation](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/utils/caching.py)
- 학습에 쓰는 법: 같은 설정의 비싼 전처리·학습 결과를 입력 해시로 캐시해 재실행을 건너뛴다.
- 함정: pickle 형식은 버전 간 호환 위험

```
checksum = _caching_checksum(inputs_dict)
filename = "%s/%s_%s.dat" % (data_dir, desc, checksum)
```

