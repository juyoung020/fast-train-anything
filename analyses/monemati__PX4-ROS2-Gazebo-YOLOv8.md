# monemati/PX4-ROS2-Gazebo-YOLOv8 (relevance: none)
PX4 SITL + Gazebo Garden + ROS 2 camera topic → `ultralytics` YOLOv8m detection demo. Keyboard MAVSDK flight, gimbal settings, Docker (GPU passthrough) + tmuxinator.
No speedup techniques. Anti-pattern: `uav_camera_det.py` `listener_callback` does synchronous inference, `cv2.imshow` and per-frame logging (queue 10) inside the callback: for training-data collection, inference should move to a separate thread or a batch.
No speed claims. Source: https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/uav_camera_det.py
