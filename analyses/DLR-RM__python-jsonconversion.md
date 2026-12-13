# DLR-RM/python-jsonconversion (relevance: none)
Python object ↔ JSON round-trip converter (`source/jsonconversion/encoder.py`, `decoder.py`). Subclasses the standard json classes; class and type restoration is restricted to an allow list (`allowed_classes`, `allow_untrusted_types=False`).
No training-speedup technique. It serializes ndarray as a text list, so it is unsuitable for storing large tensors (estimated).
Tests: `test/*.py` pytest.
Source: https://github.com/DLR-RM/python-jsonconversion/blob/1172412db09bf5aad3ac29eabf3be5cd52c005a0/source/jsonconversion/decoder.py
