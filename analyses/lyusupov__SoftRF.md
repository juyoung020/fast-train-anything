# lyusupov/SoftRF — relevance: none
commit `06a2eb359f812595bba3ca169b8aa719c38917d3`. 일반항공 근접 경보 DIY 펌웨어(FLARM·OGN·ADS-B·FANET·RemoteID 프로토콜, ESP32/nRF52/RP2040 등).
학습·시뮬 계산 없음. `software/firmware/source/SoftRF/src/TrafficHelper.cpp`: 고정 용량 교통 컨테이너(가장 먼/낮은 경보 대상을 교체), `Alarm_Vector` 선형 상대속도 충돌 예측. 관측을 고정 슬롯 + 우선순위 교체로 두는 발상만 참고.
출처: https://github.com/lyusupov/SoftRF/blob/06a2eb359f812595bba3ca169b8aa719c38917d3/software/firmware/source/SoftRF/src/TrafficHelper.cpp
