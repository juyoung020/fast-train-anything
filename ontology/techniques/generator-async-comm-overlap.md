# 파이썬 제너레이터 yield 를 통신 지점으로 써서 여러 배치의 계산·통신을 교차 실행 (`generator-async-comm-overlap`)

- 분류: `communication-overlap`
- 병목: `communication`, `host-sync`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/opt_utils.py · AsyncRuntime](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/opt_utils.py), [dion/opt_utils.py · AsyncTask](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/opt_utils.py)
- 학습에 쓰는 법: 옵티마이저 스텝 안에서 배치 i 의 all_to_all 대기 중 배치 i+1 의 Newton-Schulz 를 돌려 통신을 숨긴다.
- 함정: max_concurrent_tasks 만큼 동시에 진행 — 너무 크면 버퍼 메모리 증가

