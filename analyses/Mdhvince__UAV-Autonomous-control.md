# Mdhvince/UAV-Autonomous-control (relevance: none)
쿼드로터 RRT*·minimum snap·캐스케이드 제어·MuJoCo 데모(커밋 `3c80bf0`). 속도 기법 없음.
- 기법(수학): minimum snap 경계조건을 선형계로 모아 lstsq (`uav_ac/planning/minimum_snap.py`).
- 반면교사: RRT* 최근접 탐색이 전 노드 파이썬 루프(`uav_ac/planning/rrt.py::_find_nearest_node`), 궤적 샘플을 점마다 행렬곱·append.
출처: https://github.com/Mdhvince/UAV-Autonomous-control/blob/3c80bf022a62cb3e6eb5909a73e9d9b98ce8acfe/uav_ac/planning/rrt.py
