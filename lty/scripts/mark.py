#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动标定节点: 根据单个固定marker在世界坐标的已知位置，采集检测点，
结合odom位姿，拟合得到透视变换矩阵 H
"""

import rospy
import json
import numpy as np
import cv2
from std_msgs.msg import String
from nav_msgs.msg import Odometry

class HomographyCalibNode:
    def __init__(self):
        rospy.init_node("auto_homography_node", anonymous=False)

        # 固定marker的世界坐标 (已知)
        self.goal_world = np.array([-19, 33.0], dtype=np.float32)

        # 采样的点对
        self.pixel_pts = []
        self.world_pts = []

        # 当前机器人位姿
        self.robot_pos = np.array([0.0, 0.0, 0.0])
        self.robot_yaw = 0.0
        self.if_init = False

        # 订阅 odom
        rospy.Subscriber("/magv/odometry/gt", Odometry, self.odom_callback, queue_size=1)
        # 订阅检测结果
        rospy.Subscriber("/aruco/birdseye/detections", String, self.det_callback, queue_size=1)

        rospy.loginfo("Auto Homography Calib Node started.")
    
    # -------------------- Odom 回调 --------------------
    def odom_callback(self, msg):
        self.if_init = True
        self.robot_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z
        ])
        # yaw 提取
        q = msg.pose.pose.orientation
        x, y, z, w = q.x, q.y, q.z, q.w
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        self.robot_yaw = np.arctan2(siny_cosp, cosy_cosp)

        # -------------------- 检测结果回调 --------------------
    def world_to_local(self, world_xy, robot_pos, robot_yaw):
        """将世界坐标转换到机器人局部坐标系"""
        dx = world_xy[0] - robot_pos[0]
        dy = world_xy[1] - robot_pos[1]
        # 旋转 -yaw
        lx =  dx * np.cos(-robot_yaw) - dy * np.sin(-robot_yaw)
        ly =  dx * np.sin(-robot_yaw) + dy * np.cos(-robot_yaw)
        return np.array([lx, ly], dtype=np.float32)

    def det_callback(self, msg):
        if not self.if_init:
            return

        data = json.loads(msg.data)
        if not data:
            return
        rospy.loginfo("detect.")

        det = data[0]
        if "pixel" not in det:
            return

        pixel_xy = np.array(det["pixel"], dtype=np.float32)

        # ✅ 把固定 marker 的世界坐标变换到机器人局部
        local_xy = self.world_to_local(self.goal_world, self.robot_pos[:2], self.robot_yaw)

        self.pixel_pts.append(pixel_xy)
        self.world_pts.append(local_xy)

        rospy.loginfo(f"采集点对: pixel={pixel_xy}, local={local_xy}, 当前共 {len(self.pixel_pts)} 对")

        if len(self.pixel_pts) >= 100:   # 至少 4 对，建议 >20 更稳定
            self.compute_H()
            rospy.signal_shutdown("标定完成，节点退出")


    # -------------------- 计算 H --------------------
    def compute_H(self):
        pixel_pts = np.array(self.pixel_pts, dtype=np.float32)
        world_pts = np.array(self.world_pts, dtype=np.float32)

        H, mask = cv2.findHomography(pixel_pts, world_pts, method=0)
        rospy.loginfo("计算得到的单应性矩阵 H：")
        print(H)


if __name__ == "__main__":
    try:
        node = HomographyCalibNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
