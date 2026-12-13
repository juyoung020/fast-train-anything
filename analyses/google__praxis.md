# google/praxis
- Shift-buffer pipeline: https://github.com/google/praxis/blob/ed80fc4dae7dcbbd243c45ca971064cca8c949b6/praxis/layers/pipeline.py: M microbatches, S stages, M+S-1 iterations. A flag skips gradient computation in the bubble intervals.
- AQT int8: https://github.com/google/praxis/blob/ed80fc4dae7dcbbd243c45ca971064cca8c949b6/praxis/layers/quantization/operations.py dot_general_int: mismatched int dtypes are promoted to int32 and become slow → unify to the minimal dtype.
