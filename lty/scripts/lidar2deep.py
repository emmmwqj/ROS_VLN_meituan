#!/usr/bin/env python3
import rospy
import numpy as np
import cv2
import math
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2, Image
from cv_bridge import CvBridge

def rpy_to_matrix(roll, pitch, yaw):
    Rx = np.array([[1, 0, 0],
                   [0, math.cos(roll), -math.sin(roll)],
                   [0, math.sin(roll), math.cos(roll)]])
    Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)],
                   [0, 1, 0],
                   [-math.sin(pitch), 0, math.cos(pitch)]])
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                   [math.sin(yaw), math.cos(yaw), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx

def create_transform(xyz, rpy):
    R = rpy_to_matrix(*rpy)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T

class LidarToDepthProjector:
    def __init__(self):
        rospy.init_node("lidar_to_depth_node", anonymous=True)
        self.bridge = CvBridge()

        # 相机内参
        self.image_width = 270
        self.image_height = 180
        horizontal_fov = 2.0  # rad
        self.fx = (self.image_width / 2.0) / math.tan(horizontal_fov / 2.0)
        vertical_fov = 2.0 * math.atan(math.tan(horizontal_fov / 2.0) * self.image_height / self.image_width)
        self.fy = (self.image_height / 2.0) / math.tan(vertical_fov / 2.0)
        self.cx = self.image_width / 2.0
        self.cy = self.image_height / 2.0

        # URDF LiDAR -> Camera
        T_base_lidar = create_transform(xyz=[-0.011, 0.023, 0.480], rpy=[math.pi, 0, 0])
        T_base_cam = create_transform(xyz=[0.5, -0.04, 0.57], rpy=[0, 0.314, 0])
        self.T_cam_lidar = np.linalg.inv(T_base_cam) @ T_base_lidar

        # ROS
        rospy.Subscriber("/magv/scan/3d", PointCloud2, self.lidar_callback, queue_size=1)
        self.depth_pub = rospy.Publisher("/projected_depth/image_raw", Image, queue_size=1)
        self.filtered_cloud_pub = rospy.Publisher("/camera_filtered_points", PointCloud2, queue_size=1)

    def publish_filtered_cloud(self, points, frame_id="magv/camera_link"):
        header = rospy.Header()
        header.stamp = rospy.Time.now()
        header.frame_id = frame_id
        cloud_msg = pc2.create_cloud_xyz32(header, points)
        self.filtered_cloud_pub.publish(cloud_msg)

    def lidar_callback(self, cloud_msg):
        # LiDAR 点云
        points = np.array(list(pc2.read_points(cloud_msg, field_names=("x", "y", "z"), skip_nans=True)))
        if points.shape[0] == 0:
            return

        # LiDAR -> Camera
        pts_h = np.hstack((points, np.ones((points.shape[0], 1))))
        pts_cam = (self.T_cam_lidar @ pts_h.T).T[:, :3]

        # 参数，可根据需要调整
        z_min = 0.05  # 地面高度阈值，低于此值认为是地面

        # 相机前方 X>0 且 Z>z_min
        eps = 1e-6
        mask = (pts_cam[:, 0] > eps) & (pts_cam[:, 2] > z_min)
        pts_cam_visible = pts_cam[mask]


        X, Y, Z = pts_cam_visible[:, 0], pts_cam_visible[:, 1], pts_cam_visible[:, 2]

        # 投影到像素 (前X,左Y,上Z)
        u = (-Y * self.fx / X + self.cx).astype(np.int32)
        v = (-Z * self.fy / X + self.cy).astype(np.int32)

        # 有效像素范围
        valid = (u >= 0) & (u < self.image_width) & (v >= 0) & (v < self.image_height)
        u, v, depth = u[valid], v[valid], X[valid]

        # Z-buffer
        depth_img = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        indices = v * self.image_width + u
        np.minimum.at(depth_img.ravel(), indices, depth)
        depth_img[np.isinf(depth_img)] = 0.0

        # 仅对有点的位置做增强
        mask_nonzero = depth_img > 0.0
        depth_img_uint8 = np.zeros_like(depth_img, dtype=np.uint8)

        if np.any(mask_nonzero):
            max_depth = 20.0
            depth_nonzero = np.clip(depth_img[mask_nonzero], 0.001, max_depth)

            # 对数映射
            depth_log = np.log(depth_nonzero)

            # 自适应归一化（近亮远暗）
            min_d, max_d = np.min(depth_log), np.max(depth_log)
            depth_norm = 1.0 - (depth_log - min_d) / (max_d - min_d)  # 反转归一化
            depth_img_uint8[mask_nonzero] = (depth_norm * 255).astype(np.uint8)


        # 发布原始灰度图
        msg = self.bridge.cv2_to_imgmsg(depth_img_uint8, encoding="mono8")
        self.depth_pub.publish(msg)

        # rospy.loginfo_throttle(1, "Depth image and camera-view filtered point cloud published.")

if __name__ == "__main__":
    node = LidarToDepthProjector()
    rospy.spin()
