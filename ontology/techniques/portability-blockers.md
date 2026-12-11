# 핫스팟마다 I/O·난수·전역 상태·엔트리 스크립트 소재 등 이식 차단 사유를 붙이고 헬퍼의 차단 사유를 호출자에 전파 (`portability-blockers`)

- 분류: `diagnose`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- 근거: [src/hotspot.rs · blockers / pass_on_helper_blockers / covered_by](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/hotspot.rs)
- 학습에 쓰는 법: 환경 코드에서 난수·전역 상태 의존 함수를 먼저 분리해야 커널화가 가능함을 자동으로 알린다
- 함정: lru_cache 같은 데코레이터로 감싼 함수는 차단(이식이 데코레이터를 대체하므로)

