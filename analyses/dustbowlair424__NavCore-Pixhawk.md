# dustbowlair424/NavCore-Pixhawk (relevance: none)

- 커밋 `556f78a4`. 라즈베리파이+Pixhawk 9상태 EKF INS 파이썬 예제. 가속 기법 없음.
- 반면교사: `src/ekf_core.py`에서 `np.linalg.inv(S)` 직접 역행렬, `(I-KH)P` 갱신(Joseph 아님), F 일부 유한차분.
- 주의: README가 `tests/Nav_Pixhawk_Core_1.2.zip` 바이너리 다운로드를 유도 — 내려받지 않음, 악성 배포 패턴 의심.
- 출처: https://github.com/dustbowlair424/NavCore-Pixhawk/blob/556f78a40b978cddef4a430d856a2af4eb3fca75/src/ekf_core.py
