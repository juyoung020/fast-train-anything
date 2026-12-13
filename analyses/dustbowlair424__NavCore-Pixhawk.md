# dustbowlair424/NavCore-Pixhawk (relevance: none)

- Commit `556f78a4`. A Python example of a 9-state EKF INS on a Raspberry Pi + Pixhawk. No acceleration techniques.
- Anti-pattern: in `src/ekf_core.py`, `np.linalg.inv(S)` direct matrix inverse, `(I-KH)P` update (not Joseph form), part of F by finite differences.
- Caution: the README steers users toward downloading a `tests/Nav_Pixhawk_Core_1.2.zip` binary; it was not downloaded, and a malicious distribution pattern is suspected.
- Source: https://github.com/dustbowlair424/NavCore-Pixhawk/blob/556f78a40b978cddef4a430d856a2af4eb3fca75/src/ekf_core.py
