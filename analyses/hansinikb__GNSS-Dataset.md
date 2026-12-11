# hansinikb/GNSS-Dataset (relevance: none)

- GNSS 스푸핑 탐지용 안드로이드 로그 데이터셋(Fix 13,828행·Raw 298,363행, README)과 pandas 전처리 스크립트뿐이다.
- 성능·수치 최적화 기법은 없다.
- 반면교사: `Basic_processing.py::generate_approx_labels` 가 두 로그의 타임스탬프 정렬을 파이썬 while 루프와 `df['col'][i]=` 체인 대입으로 행마다 처리하고 경고를 꺼 버린다. `pandas.merge_asof` 한 번이면 같은 일을 벡터화로 끝낸다.
- 출처: https://github.com/hansinikb/GNSS-Dataset/blob/8e8e4faf4e4df10e5e7f1c07a916c8112a498bca/Basic_processing.py
