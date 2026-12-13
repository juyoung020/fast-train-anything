# Mdhvince/UAV-Autonomous-control (relevance: none)
Quadrotor RRT*, minimum snap, cascaded control, MuJoCo demo (commit `3c80bf0`). No speed techniques.
- Technique (math): minimum-snap boundary conditions are gathered into a linear system and solved with lstsq (`uav_ac/planning/minimum_snap.py`).
- Anti-pattern: RRT* nearest-neighbor search is a Python loop over all nodes (`uav_ac/planning/rrt.py::_find_nearest_node`), and trajectory samples are matrix-multiplied and appended point by point.
Source: https://github.com/Mdhvince/UAV-Autonomous-control/blob/3c80bf022a62cb3e6eb5909a73e9d9b98ce8acfe/uav_ac/planning/rrt.py
