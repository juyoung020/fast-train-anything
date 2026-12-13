# lyusupov/SoftRF — relevance: none
commit `06a2eb359f812595bba3ca169b8aa719c38917d3`. DIY firmware for general-aviation proximity warning (FLARM, OGN, ADS-B, FANET, RemoteID protocols, ESP32/nRF52/RP2040, etc.).
No training or simulation computation. `software/firmware/source/SoftRF/src/TrafficHelper.cpp`: a fixed-capacity traffic container (replacing the farthest/lowest-alert target), `Alarm_Vector` linear relative-velocity collision prediction. Only the idea of holding observations in fixed slots + priority replacement is worth noting.
Source: https://github.com/lyusupov/SoftRF/blob/06a2eb359f812595bba3ca169b8aa719c38917d3/software/firmware/source/SoftRF/src/TrafficHelper.cpp
