# mathLab/BladeX
프로펠러 블레이드 매개변수 형상 생성(OpenCASCADE → IGES/STL). 고속화 기법 없음, 관련도 none.
반면교사: `bladex/ndinterpolator.py::reconstruct_f` 가 가중치 행렬 계산 후 출력을 파이썬 이중 루프로 누적(행렬-벡터 곱 한 번이면 됨).
출처: https://github.com/mathLab/BladeX/blob/416ce2a9cc7f6028ed7212c0d34f3b269817e883/bladex/ndinterpolator.py
