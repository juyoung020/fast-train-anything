# linesearch 의 jv=J@search·이차 계수·qacc/Ma/Jaref 갱신을 한 커널로, alpha 3개 동시 평가, 필요한 분기 안에서만 늦게 로드 (`kernel-fusion`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-roundtrip`, `register-pressure`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · 설계 주석 (약 1080행) / fuse_jv = m.nv <= 50 and ...](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: 반복 솔버 내부 단계들을 합쳐 전역 메모리 왕복 제거
- 함정: 실패 사례: EFC 데이터를 공유메모리 tile 에 캐시 — 효과 없음(주석)

```
fuse_jv = m.nv <= 50 and (not m.is_sparse or (cuda and d.nworld >= 4 * sm_count))
jv_stream = None if fuse_jv else side_stream(d.qacc.device)
```

