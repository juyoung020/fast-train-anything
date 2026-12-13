# Cold-start guess as a dynamically consistent 'hold in place' trajectory rather than linear interpolation (`dynamically-consistent-cold-guess`)

- Category: `warm-start-continuation`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: The cold-start guess is a 'stay in place' (dynamically consistent) trajectory rather than linear interpolation

## Cases

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- Evidence: [alvik_mpc_tutorial/mpc.py · MPCSolver._reset_guess](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py)
- Effect: claim: The straight-line guess fails with 0 iterations near obstacles, the stop guess converges in 13-49; source: alvik_mpc_tutorial/mpc.py; conditions: Alvik robot, N=100, fatrop tol 1e-3
- Use in training: Use a 'hold current state' trajectory as the MPC/trajectory-optimization initial value right after a reset to reduce first-solve failures.
- Pitfalls: A straight-line guess toward the goal strongly violates the dynamics-connection constraints and the interior point fails at the first step

```
A straight-line-to-goal guess was tried and measured WORSE near an obstacle's
keep-out (0-iteration failures vs. 13-49 for the stationary guess) -- a dynamically
inconsistent trajectory is a worse starting point than simply not moving.
```

