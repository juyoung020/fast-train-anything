# collate 결과를 공유메모리 아레나에 미리 잡은 버퍼로 torch.stack/cat(out=) 직접 기록(중간 배치 복사 제거) (`direct-collate-into-output`)

- 분류: `memory-layout`
- 병목: `memory-roundtrip`, `serialization`
- 사용 저장소: 1개

## 사례

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- 근거: [docs/source/optimization_techniques/direct_allocations.rst · torch.stack(parts, out=out) / unit.seal()](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/direct_allocations.rst), [src/spdl/pipeline/_arena/_shm.py · 공유메모리 아레나](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/src/spdl/pipeline/_arena/_shm.py)
- 학습에 쓰는 법: 롤아웃 배치는 최종 버퍼(핀·공유메모리)에 바로 쌓아 stack 후 복사를 없앤다
- 함정: 봉인 전 예외는 예약을 취소(반쯤 쓴 배치 공개 금지), 봉인 뒤 수정 금지
- 함정: 워커마다 풀 하나(공유 쓰기 커서 금지)

```
with pool.reserve() as unit:
    ...
    torch.stack(parts, out=out)
    ticket = unit.seal()
```

