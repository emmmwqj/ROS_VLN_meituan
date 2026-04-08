#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
import cv2
import cv2.aruco as aruco
import numpy as np
import math
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge


class ArucoDebugNode:
    def __init__(self):
        rospy.init_node("aruco_debug_node", anonymous=False)
        self.bridge = CvBridge()

        # 相机参数 (保持与你原始代码一致)
        image_width = 1080
        image_height = 720
        horizontal_fov = 2.0  # 弧度

        fx = (image_width / 2.0) / math.tan(horizontal_fov / 2.0)
        fy = fx
        cx = image_width / 2.0
        cy = image_height / 2.0

        self.camera_matrix = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ])
        self.dist_coeffs = np.zeros(5)

        self.aruco_size = 1.0  # 米
        self.aruco_dict = aruco.Dictionary_get(aruco.DICT_4X4_50)
        self.aruco_params = aruco.DetectorParameters_create()
        # 打印检测参数，确认是否过于严格
        rospy.loginfo(f"Aruco参数: minMarkerPerimeterRate={self.aruco_params.minMarkerPerimeterRate}, "
                      f"maxMarkerPerimeterRate={self.aruco_params.maxMarkerPerimeterRate}, "
                      f"adaptiveThreshWinSizeMin={self.aruco_params.adaptiveThreshWinSizeMin}, "
                      f"adaptiveThreshWinSizeMax={self.aruco_params.adaptiveThreshWinSizeMax}")

        # 订阅相机图像
        rospy.Subscriber("/magv/camera/image_compressed/compressed",
                         CompressedImage, self.image_callback)

        rospy.loginfo("Aruco debug node initialized.")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")

            # 检测 Aruco
            corners, ids, rejected = aruco.detectMarkers(
                cv_image, self.aruco_dict, parameters=self.aruco_params
            )

            # 打印检测结果
            rospy.loginfo(f"检测到标记数量: {0 if ids is None else len(ids)}, 被拒绝数量: {len(rejected)}")


            if ids is not None and len(ids) > 0:
                # 绘制标记
                aruco.drawDetectedMarkers(cv_image, corners, ids)

                # 姿态估计
                rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                    corners, self.aruco_size, self.camera_matrix, self.dist_coeffs
                )

                for i, id in enumerate(ids):
                    cv2.drawFrameAxes(
                        cv_image,
                        self.camera_matrix,
                        self.dist_coeffs,
                        rvecs[i],
                        tvecs[i],
                        0.2   # 坐标轴长度（米）
                    )
                    t = tvecs[i][0]
                    rospy.loginfo(
                        f"检测到ID {id[0]} -> 相机坐标: x={t[0]:.2f}, y={t[1]:.2f}, z={t[2]:.2f}"
                    )

            # # OpenCV显示
            # cv2.imshow("Aruco Detection Debug", cv_image)
            # cv2.waitKey(1)

        except Exception as e:
            rospy.logwarn(f"图像处理出错: {e}")

    def run(self):
        rospy.spin()


if __name__ == "__main__":
    try:
        node = ArucoDebugNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
    finally:
        cv2.destroyAllWindows()
