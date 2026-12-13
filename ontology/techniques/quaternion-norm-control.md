# Normalization control term c_q for integrating non-unit quaternions (`quaternion-norm-control`)

- Category: `precision`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Normalization control term c_q for non-unit quaternion integration

## Cases

### [nasa/simupy-flight](../../analyses/nasa__simupy-flight.md)

- Evidence: [simupy_flight/__init__.py · Vehicle input [6] c_q - scaling parameter for non-unit quaternion kinematics integration](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/__init__.py), [simupy_flight/kinematics.py · c_q*q_0 - omega_Y*x1 ...](https://github.com/nasa/simupy-flight/blob/70754e6916afc206e8c0abb386d1a9c98bf8f561/simupy_flight/kinematics.py)
- Use in training: In fixed-step FP32 integration, suppress quaternion norm drift with a differential-equation term instead of normalizing every step

