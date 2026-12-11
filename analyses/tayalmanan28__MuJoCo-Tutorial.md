# tayalmanan28/MuJoCo-Tutorial 분석

## 개요
MuJoCo 교육용 저장소. 노트북 00~10 + `examples/` 18개. 가속 관련은 `07_mjx.ipynb`, `examples/mjx_parallel.py`, `10_troubleshooting.ipynb` "Problem 7". commit 7cb080d.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 고정 수치 없음 | - | 노트북이 실행 시 steps/sec 출력. "Ideal batch size: 1024–8192" 권장만 |

## 기법
1. **jit + vmap + scan** — `examples/mjx_parallel.py`: `mjx.put_model/put_data` → `jax.vmap(lambda vel: mjx_data.replace(qvel=vel))` 로 배치 초기 상태 → `lax.scan` 으로 100 스텝 → 그 함수를 vmap. 모델은 공유(`in_axes=(None, 0)`).
2. **측정** — 첫 jit 호출 제외, `block_until_ready()` 후 시간.
3. **렌더 데시메이션** — 5 스텝마다만 `mjx.get_data_into` 로 CPU 로 옮겨 렌더.
4. **성능 팁(노트북 10)** — 매 스텝 렌더 금지, 안정하면 dt 0.005, geom/접촉 줄이기, RL 은 MJX, mj_step 주위 파이썬 루프 피하기.

## 반면교사
- `domain_randomization.py`: 에피소드마다 `MjModel.from_xml_string` 재파싱 + 렌더러 재생성. `model.opt.gravity` 등은 그대로 바꿀 수 있으니 한 번만 만들면 됨.
- 노트북 07 배치 처리량은 파이썬 for 로 매 스텝 호출 — scan 판과 비교하지 않음.

## 출처
- https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py
- https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/07_mjx.ipynb
- https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/10_troubleshooting.ipynb
- https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/domain_randomization.py
