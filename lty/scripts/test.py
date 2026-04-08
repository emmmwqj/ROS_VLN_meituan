#!/usr/bin/env python3
# debug_camera_axis.py
import numpy as np
import math

def rpy_to_rot_urdf(rpy):
    roll, pitch, yaw = rpy
    cr = math.cos(roll); sr = math.sin(roll)
    cp = math.cos(pitch); sp = math.sin(pitch)
    cy = math.cos(yaw); sy = math.sin(yaw)
    R_x = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    R_y = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    R_z = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    return R_z @ R_y @ R_x

def rpy_to_rot_alt(rpy):
    # alternative order Rx @ Ry @ Rz (for testing)
    roll, pitch, yaw = rpy
    cr = math.cos(roll); sr = math.sin(roll)
    cp = math.cos(pitch); sp = math.sin(pitch)
    cy = math.cos(yaw); sy = math.sin(yaw)
    R_x = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    R_y = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    R_z = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    return R_x @ R_y @ R_z

def pose_to_homogeneous(xyz, rpy, alt_order=False):
    if alt_order:
        R = rpy_to_rot_alt(rpy)
    else:
        R = rpy_to_rot_urdf(rpy)
    T = np.eye(4)
    T[:3,:3] = R
    T[:3,3] = xyz
    return T

# 你的 Gazebo 数值
livox_xyz = np.array([-0.011, 0.023, 0.480])
livox_rpy = np.array([3.1416, 0.0, 0.0])
cam_xyz = np.array([0.5, -0.04, 0.57])
cam_rpy = np.array([0.0, 0.314, 0.0])

# 实验开关：尝试翻转 pitch 符号 或 用替代旋转顺序
try_flip_pitch_sign = False
use_alt_rpy_order = False

cam_rpy_test = cam_rpy.copy()
if try_flip_pitch_sign:
    cam_rpy_test[1] = -cam_rpy_test[1]

T_base_lidar = pose_to_homogeneous(livox_xyz, livox_rpy, alt_order=use_alt_rpy_order)
T_base_cam = pose_to_homogeneous(cam_xyz, cam_rpy_test, alt_order=use_alt_rpy_order)
T_cam_lidar = np.linalg.inv(T_base_cam) @ T_base_lidar

print("T_base_lidar:\n", T_base_lidar)
print("T_base_cam:\n", T_base_cam)
print("T_cam_lidar (cam <- lidar):\n", T_cam_lidar)

# 相机光轴在 base frame（camera frame 光轴用 [0,0,1]）
cam_axis_base = T_base_cam[:3,:3] @ np.array([0.0, 0.0, 1.0])
print("camera optical axis expressed in base frame (T_base_cam * [0,0,1]):", cam_axis_base)
# 也打印 camera optical axis expressed in lidar frame:
cam_axis_lidar = np.linalg.inv(T_base_lidar)[:3,:3] @ cam_axis_base
print("camera optical axis expressed in lidar frame:", cam_axis_lidar)

# 测试把若干 lidar-frame 点（例如前方0.5m,上方0m,右方0m）映到 camera frame
sample_pts_lidar = np.array([
    [0.5, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, 0.0, 0.5],
    [-0.5,0.0,0.0],
], dtype=float)

for i,p in enumerate(sample_pts_lidar):
    p_h = np.hstack([p, 1.0])
    p_cam = (T_cam_lidar @ p_h)[:3]
    print(f"lidar p[{i}] {p} -> cam {p_cam}")

print("\nInterpretation hints:")
print("- If camera optical axis in base has negative Z (third component < 0), the camera 'looks' downwards in base frame under our axis assumptions.")
print("- If many sample p_cam have negative Z, they are behind the camera assuming camera forward=+Z.")
print("- Try toggling try_flip_pitch_sign or use_alt_rpy_order to see which fixes the sign/direction.")
