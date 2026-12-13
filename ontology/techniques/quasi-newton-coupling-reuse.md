# Accelerate fixed-point coupling with IQN-ILS quasi-Newton + past time-window column reuse + QR filter (`quasi-newton-coupling-reuse`)

- Category: `warm-start-continuation`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Accelerate fixed-point coupling iteration with IQN-ILS quasi-Newton + reuse of columns from past time windows + a QR filter

## Cases

### [precice/precice](../../analyses/precice__precice.md)

- Evidence: [src/acceleration/BaseQNAcceleration.cpp · timeWindowsReused / applyFilter / _qrV.reset](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/acceleration/BaseQNAcceleration.cpp), [src/acceleration/IQNILSAcceleration.cpp · R.triangularView<Upper>().solve(Q.transpose() * residuals)](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/acceleration/IQNILSAcceleration.cpp)
- Use in training: Cut implicit-coupling (physics-control, multiple solvers) iteration counts by reusing difference information from previous steps
- Pitfalls: If columns are nearly linearly dependent there is an ill-conditioning warning and a filter (QR1/QR2/QR3) deletes columns
- Pitfalls: QR recomputation is needed when the preconditioner is updated (requireNewQR)

