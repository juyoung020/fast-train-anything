# simmeon/aircraft-stability
- 안정 미계수 → 종방향 선형 A,B → 극점·응답을 그리는 교육용 웹앱(mathjs, Chart.js). relevance: none.
- 유일한 기법: `main.js` `mainLoop` 의 고정 dt(0.004 s) 누적기 + requestAnimationFrame (fixed-timestep-accumulator). 적분은 `solver.js` 오일러.
- 출처: https://github.com/simmeon/aircraft-stability/blob/fcf1f56e2f4c9ed4c52811748483b2e15c51d6e1/main.js
