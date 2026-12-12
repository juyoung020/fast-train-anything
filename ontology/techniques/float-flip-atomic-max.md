# float 비트를 부호 뒤집기로 uint 순서 보존 키로 바꾸고 (깊이/인덱스) 를 uint64 하나로 묶어 atomic_max 한 번에 argmax (`float-flip-atomic-max`)

- 분류: `thread-sync-reduction`
- 병목: `instruction-throughput`, `lock-contention`
- 사용 저장소: 1개

다른 이름: float 비트를 부호 뒤집기로 uint 순서 보존 키로 바꾸고 (깊이|인덱스) 를 uint64 하나로 묶어 atomic_max 한 번에 argmax, 비교 후에만 원자 연산

## 사례

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [newton/_src/geometry/contact_reduction.py · float_flip / float_unflip](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction.py), [newton/_src/geometry/contact_reduction_global.py · reduction_update_slot](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction_global.py)
- 학습에 쓰는 법: GPU 에서 "최댓값을 가진 원소" 를 락 없이 원자 1번으로 뽑는 표준 기법
- 함정: 비원자 선읽기 후 비교는 낡은 값일 수 있으나 atomic_max 가 최종 정확성 보장

```
uint32_t mask = (uint32_t)(-(int)(i >> 31)) | 0x80000000;  return i ^ mask;
if values[value_idx] < value:          # Check before atomic to reduce contention
    wp.atomic_max(values, value_idx, value)
```

