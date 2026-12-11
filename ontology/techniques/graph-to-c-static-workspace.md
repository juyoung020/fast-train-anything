# 그래프에서 C 생성 — arg/res/work 구조체 사전 할당, malloc 없음 (`graph-to-c-static-workspace`)

- 분류: `codegen`
- 병목: `memory-capacity`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/_core/_codegen/_codegen.py · codegen](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_codegen/_codegen.py), [src/archimedes/_core/_codegen/_templates/c_api.c.j2 · {{ function_name }}_step](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_codegen/_templates/c_api.c.j2)
- 학습에 쓰는 법: 학습한 정책·필터·플랜트 모델을 MCU/HIL 용 할당 없는 C 로 내보내 실시간 스텝을 보장
- 함정: 상태 갱신은 arg.state = res.state_new 처럼 수동 복사
- 함정: float_type 로 float32 생성 가능하나 정확도 검증은 사용자 몫

```
_Static_assert(sizeof(arg_t) == input_size * sizeof(float_type),
    "Non-contiguous arg struct; please enable -fpack-struct or equivalent.");
...
return func(kernel_arg, kernel_res, work->iw, work->w, 0);
```

