# peterdsharpe/AeroSandbox

- 커밋 `edad83dd`, Python(CasADi), MIT, 별 1.4k. 항공기 설계 최적화 프레임워크.
- relevance: partial — 미분 가능 물리 + 큰 희소 NLP 풀이의 실무 요령.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| "design problems with tens of thousands of decision variables solve in seconds on a laptop" | README.md | 정성, 벤치 없음 |

## 기법
| id | 위치 | 요점 |
|---|---|---|
| `dual-backend-dispatch` | `numpy/determine_type.py`, `numpy/arithmetic_monadic.py` | `is_casadi_type`면 CasADi, 아니면 numpy |
| `variable-scale-log-transform` | `optimization/opti.py::variable` | `var = scale*x`, 로그 변환 `exp(log_scale*x)` |
| `freeze-variables-as-parameters` | `Opti(variable_categories_to_freeze, freeze_style)` | 범주 동결을 파라미터로, 캐시 파일에서 값 로드 |
| `param-sweep-warm-start` | `Opti.solve_sweep` | 직전 해로 다음 풀이 시작(직렬) |
| `smooth-surrogate-functions` | `numpy/surrogate_model_tools.py::softmax` | hardness로 매끈함 조절 |
| `ipopt-options-tuning` | `Opti.solve` | `mu_strategy=adaptive`, `fast_step_computation`, jit/expand |

```python
if not log_transform:
    var = scale * super().variable(n_vars)
else:
    log_scale = scale / init_guess
    log_var = log_scale * super().variable(n_vars)
    var = np.exp(log_var)
```

## 검증
- 모듈별 pytest. 성능 벤치 없음.

## 반면교사
- jit/expand 옵션이 "TODO document, add unit tests".

## 학습에 쓰는 법
- 환경 코드를 백엔드 중립으로, 보상의 max/clip은 매끈하게, 스케일 큰 파라미터는 로그 공간.

## 출처
- https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py
- https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/determine_type.py
- https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/surrogate_model_tools.py
- https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/README.md
