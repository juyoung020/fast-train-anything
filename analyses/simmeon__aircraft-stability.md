# simmeon/aircraft-stability
- An educational web app (mathjs, Chart.js) that goes from stability derivatives → longitudinal linear A,B → draws poles and responses. relevance: none.
- The only technique: a fixed-dt (0.004 s) accumulator in `main.js` `mainLoop` + requestAnimationFrame (fixed-timestep-accumulator). Integration is `solver.js` Euler.
- Source: https://github.com/simmeon/aircraft-stability/blob/fcf1f56e2f4c9ed4c52811748483b2e15c51d6e1/main.js
