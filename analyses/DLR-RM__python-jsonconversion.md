# DLR-RM/python-jsonconversion (relevance: none)
파이썬 객체 ↔ JSON 왕복 변환기(`source/jsonconversion/encoder.py`, `decoder.py`). 표준 json 클래스 상속, 클래스·타입 복원은 허용 목록(`allowed_classes`, `allow_untrusted_types=False`)으로 제한.
학습 고속화 기법 없음. ndarray 를 리스트로 텍스트 직렬화하므로 큰 텐서 저장엔 부적합(추정).
테스트: `test/*.py` pytest.
출처: https://github.com/DLR-RM/python-jsonconversion/blob/1172412db09bf5aad3ac29eabf3be5cd52c005a0/source/jsonconversion/decoder.py
