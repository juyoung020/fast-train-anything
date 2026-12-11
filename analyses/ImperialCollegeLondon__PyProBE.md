# ImperialCollegeLondon/PyProBE

## 개요
배터리 시험 데이터 처리(Polars 기반). 수치 해석 고속화는 없고 데이터 파이프라인 기법(지연 질의, 열 지향 캐시)만 학습 데이터 준비에 참고.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| Polars 기반으로 pandas 수동 필터보다 빠름 | README.md | 그림(execution_time.png)만, 수치 없음 |

## 기법
1. **LazyFrame 지연 질의** — `filters.py`, `cyclers/basecycler.py::get_pyprobe_dataframe`. 함정: 반복 get()은 계획 재실행 → collect 먼저.
2. **Parquet 한 번 변환 캐시** — `BaseCycler.process`, lz4/zstd 선택, 있으면 건너뜀.
3. **구간 번호 식** — `event_expr`: diff→ne→cum_sum.

## 검증·측정
- pytest, 성능 노트북 2개(timeit).

## 반면교사
- 지연 결과 반복 조회.

## 출처
- https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/cyclers/basecycler.py
- https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/filters.py
- https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/docs/source/examples/maximising-performance.ipynb
