# monemati/PX4-ROS2-Gazebo-YOLOv8 (relevance: none)
PX4 SITL + Gazebo Garden + ROS 2 카메라 토픽 → `ultralytics` YOLOv8m 탐지 데모. 키보드 MAVSDK 비행, 짐벌 설정, Docker(GPU 패스스루) + tmuxinator.
고속화 기법 없음. 반면교사: `uav_camera_det.py` `listener_callback` 이 콜백 안에서 동기 추론·`cv2.imshow`·매 프레임 로그(큐 10) — 학습 데이터 수집이라면 추론을 별도 스레드/배치로 빼야 함.
속도 주장 없음. 출처: https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8/blob/1cdb63380f79ac32a7d110e91aa5b6c3344c5050/uav_camera_det.py
