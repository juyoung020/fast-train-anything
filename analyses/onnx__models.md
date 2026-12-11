# onnx/models (relevance: none)
ONNX 사전학습 모델 동물원. 지원 종료, Hugging Face `onnxmodelzoo` 로 이전. 학습·시뮬 코드 없음.
건질 것: 모델별 `test_data_set_*` 입력/기대출력으로 백엔드 대조(내보내기 검증), TurnkeyML `turnkey_stats.yaml` 의 장비·버전·연산 수 기록, Intel Neural Compressor 정확도 기준 INT8 양자화 안내.
학습 활용: 정책 ONNX 내보내기 후 고정 입력 대조, 배포용 INT8 은 승률 하한으로 판정.
출처: https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/README.md
