# GPU 시뮬용 모델 변형 — 메시 대신 원시도형 충돌, 볼록 껍질 정점 상한(maxhullvert=32), 타원→피라미드 원뿔, impratio·condim 축소 (`gpu-friendly-model-variant`)

- 분류: `contact-collision`
- 병목: `algorithmic-complexity`, `branch-divergence`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_menagerie](../../analyses/google-deepmind__mujoco_menagerie.md)

- 근거: [aloha/mjx_aloha.patch · aloha.xml → mjx_aloha.xml](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/aloha/mjx_aloha.patch), [README.md · <model>_mjx.xml / scene_mjx.xml](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/README.md)
- 학습에 쓰는 법: GPU 배치 RL 용 로봇 모델은 충돌을 원시도형·저정점 볼록 껍질로 바꾸고 condim·원뿔 종류를 줄여 world당 접촉 비용을 낮춘다.
- 함정: 게인·마찰·접촉 차원이 바뀌므로(kp 2000→365, condim 6→3) 원본과 동역학이 다름 — 정책 sim2real 은 변형 모델 기준으로 재검증
- 함정: 추정: 기본 cone 은 pyramidal 이 되어 MJWarp 의 타원 원뿔 분기 제거

```
-  <option cone="elliptic" impratio="10"/>
+  <option impratio="5"/>
+    <mesh maxhullvert="32"/>
-        <geom group="3" type="mesh" condim="6" friction="1 5e-3 5e-4" solref=".01 1"/>
+        <geom group="4" type="mesh" contype="0" conaffinity="0"/>   (메시 충돌 끔)
+    <geom class="primitive_collision" type="capsule" fromto="..." size="0.03"/>
```

