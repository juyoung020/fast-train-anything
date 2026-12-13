# TetherLRS/TetherLRS — relevance: none
commit `329048bf2b9ab6716df661a1686e5668e90d39dc`. Long-range telemetry modem firmware based on mLRS (ESP, STM32, SX1280/SX127x/LR1121), SiK-compatible AT commands, Tauri configuration tool.
No training or simulation computation. General techniques are the README's "if the link is congested, send the freshest copy of a state message first" (freshest-state-first, new technique), mavlinkX compression, RADIO_STATUS flow control, and dynamic transmit power.
Source: https://github.com/TetherLRS/TetherLRS/blob/329048bf2b9ab6716df661a1686e5668e90d39dc/README.md
