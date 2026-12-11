# google/praxis
- 시프트 버퍼 파이프라인: https://github.com/google/praxis/blob/ed80fc4dae7dcbbd243c45ca971064cca8c949b6/praxis/layers/pipeline.py — M 마이크로배치, S 단계, M+S-1 반복. 버블 구간 기울기 계산 생략 플래그.
- AQT int8: https://github.com/google/praxis/blob/ed80fc4dae7dcbbd243c45ca971064cca8c949b6/praxis/layers/quantization/operations.py dot_general_int — 불일치 int dtype 은 int32 승격돼 느림 → 최소 dtype 으로 통일.
