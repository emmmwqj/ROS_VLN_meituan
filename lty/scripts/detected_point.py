#!/usr/bin/env python3
import rospy
import numpy as np
import cv2
import math
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2, CompressedImage, Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from sensor_msgs import point_cloud2
import json
from visualization_msgs.msg import Marker
from sklearn.cluster import DBSCAN
from nav_msgs.msg import Odometry
import time

class LidarToDepthProcessor:
    def __init__(self):
        rospy.init_node("lidar_depth_processor", anonymous=True)
        self.bridge = CvBridge()

        # 相机参数（根据实际相机调整）
        self.image_width = 270
        self.image_height = 180
        horizontal_fov = 2.0
        self.fx = (self.image_width / 2.0) / math.tan(horizontal_fov / 2.0)
        vertical_fov = 2.0 * math.atan(math.tan(horizontal_fov / 2.0) * self.image_height / self.image_width)
        self.fy = (self.image_height / 2.0) / math.tan(vertical_fov / 2.0)
        self.cx = self.image_width / 2.0
        self.cy = self.image_height / 2.0

        # 固定外参：相机-激光雷达
        self.T_cam_lidar = self.compute_transform()

        # 数据缓存
        self.color_image = None
        self.depth_img_uint8 = None
        self.lidar_points = None
        self.points_cam = None
        self.mask_valid = None
        self.odom_twist_z = None

        # 保存最新里程计变换矩阵 odom→base
        self.T_odom_base = np.eye(4)

        # ROS订阅与发布
        rospy.Subscriber("/magv/camera/image_compressed/compressed", CompressedImage, self.image_callback, queue_size=1)
        rospy.Subscriber("/magv/scan/3d", PointCloud2, self.lidar_callback, queue_size=1)
        rospy.Subscriber("/yolo/detections", String, self.detection_callback, queue_size=1)
        rospy.Subscriber("/magv/odometry/gt", Odometry, self.odom_callback, queue_size=1)

        self.pub_cloud = rospy.Publisher("/selected_points", PointCloud2, queue_size=10)
        self.pub_marker = rospy.Publisher("/detected_marker", Marker, queue_size=1)
        self.pub_position = rospy.Publisher("/detected_positions", String, queue_size=1)
        self.depth_pub = rospy.Publisher("/projected_depth/image_raw", Image, queue_size=1)
        self.depth_with_boxes_pub = rospy.Publisher("/projected_depth/with_boxes", Image, queue_size=1)

    # --------------------- 坐标变换工具 ---------------------
    def rpy_to_matrix(self, roll, pitch, yaw):
        Rx = np.array([[1,0,0],
                       [0,math.cos(roll),-math.sin(roll)],
                       [0,math.sin(roll),math.cos(roll)]])
        Ry = np.array([[math.cos(pitch),0,math.sin(pitch)],
                       [0,1,0],
                       [-math.sin(pitch),0,math.cos(pitch)]])
        Rz = np.array([[math.cos(yaw),-math.sin(yaw),0],
                       [math.sin(yaw),math.cos(yaw),0],
                       [0,0,1]])
        return Rz @ Ry @ Rx

    def create_transform(self, xyz, rpy):
        T = np.eye(4)
        T[:3,:3] = self.rpy_to_matrix(*rpy)
        T[:3,3] = xyz
        return T

    def compute_transform(self):
        # lidar→base
        T_base_lidar = self.create_transform([-0.011, 0.023, 0.480], [math.pi,0,0])
        # cam→base
        T_base_cam   = self.create_transform([0.5, -0.04, 0.57], [0,0.314,0])
        return np.linalg.inv(T_base_cam) @ T_base_lidar

    def odom_callback(self, msg):
        # 从里程计获取 odom→base 的变换矩阵
        self.odom_twist_z = msg.twist.twist.angular.z
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        z = msg.pose.pose.position.z
        q = msg.pose.pose.orientation
        qw, qx, qy, qz = q.w, q.x, q.y, q.z

        # 四元数转旋转矩阵
        R = np.array([
            [1-2*qy*qy-2*qz*qz, 2*qx*qy-2*qz*qw,   2*qx*qz+2*qy*qw],
            [2*qx*qy+2*qz*qw,   1-2*qx*qx-2*qz*qz, 2*qy*qz-2*qx*qw],
            [2*qx*qz-2*qy*qw,   2*qy*qz+2*qx*qw,   1-2*qx*qx-2*qy*qy]
        ])
        T = np.eye(4)
        T[:3,:3] = R
        T[:3,3] = [x, y, z]
        self.T_odom_base = T

    # --------------------- 回调函数 ---------------------
    def image_callback(self, msg):
        self.color_image = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")

    def lidar_callback(self, cloud_msg):
        points = np.array(list(pc2.read_points(cloud_msg, field_names=("x","y","z"), skip_nans=True)))
        if points.shape[0] == 0:
            return

        # 初步过滤（高度和前方）
        points = points[(points[:, 2] < 0.40) & (points[:, 0] > 0.5)]

        # 齐次坐标 -> 相机系
        pts_h = np.hstack((points, np.ones((points.shape[0],1))))
        pts_cam = (self.T_cam_lidar @ pts_h.T).T[:,:3]

        # 有效点（避免除0/后方）
        distances = np.linalg.norm(pts_cam, axis=1)
        mask = distances > 0.3
        pts_cam = pts_cam[mask]
        points = points[mask]

        if pts_cam.shape[0] == 0:
            return

        # -------- 显式 FOV 筛选 --------
        horizontal_angle = np.arctan2(-pts_cam[:,1], pts_cam[:,0])
        vertical_angle   = np.arctan2(-pts_cam[:,2], pts_cam[:,0])
        mask_fov = (np.abs(horizontal_angle) <= 1.0) & (np.abs(vertical_angle) <= 1.0)  # 与初始化 FOV 对应
        pts_cam = pts_cam[mask_fov]
        points = points[mask_fov]

        if pts_cam.shape[0] == 0:
            return

        # 投影到像素平面
        X, Y, Z = pts_cam[:,0], pts_cam[:,1], pts_cam[:,2]
        u = (-Y * self.fx / X + self.cx).astype(int)
        v = (-Z * self.fy / X + self.cy).astype(int)
        valid = (u >= 0) & (u < self.image_width) & (v >= 0) & (v < self.image_height)

        u, v, depth = u[valid], v[valid], X[valid]
        points = points[valid]

        # 深度图
        depth_img = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        if u.size > 0:
            lin_idx = v * self.image_width + u
            np.minimum.at(depth_img.ravel(), lin_idx, depth)

        self.depth_img_uint8 = (np.clip(depth_img, 0, 20) / 20 * 255).astype(np.uint8)
        self.depth_img_uint8[np.isinf(depth_img)] = 0

        # 更新点云 & mask_valid
        self.lidar_points = points
        self.points_cam = pts_cam
        self.mask_valid = np.ones(len(points), dtype=bool)

        # 发布灰度图
        max_display_depth = 20.0
        depth_img_clipped = np.clip(depth_img, 0.0, max_display_depth)
        depth_img_uint8 = (depth_img_clipped / max_display_depth * 255).astype(np.uint8)
        depth_msg = self.bridge.cv2_to_imgmsg(depth_img_uint8, encoding="mono8")
        self.depth_pub.publish(depth_msg)

    def detection_callback(self, msg):
        if self.color_image is None or self.depth_img_uint8 is None or self.points_cam is None or self.T_odom_base is None:
            return
        try:
            detections = json.loads(msg.data)
        except Exception as e:
            rospy.logwarn(f"Failed to parse JSON: {e}")
            return

        # 转为彩色图用于可视化
        depth_vis = cv2.cvtColor(self.depth_img_uint8, cv2.COLOR_GRAY2BGR)
        odom_objects = []

        for det in detections:
            cls_name = det.get("class", "")
            bbox = det.get("bbox", [0, 0, 0, 0])
            conf = det.get("conf", 0.0)
            if len(bbox) != 4: 
                continue
            x1, y1, x2, y2 = bbox
            H_color, W_color = self.color_image.shape[:2]
            scale_x = self.image_width / W_color
            scale_y = self.image_height / H_color
            dx1, dx2 = int(x1 * scale_x), int(x2 * scale_x)
            dy1, dy2 = int(y1 * scale_y), int(y2 * scale_y)

            # ---------------- 更鲁棒的深度裁剪 ----------------
            depth_crop = self.depth_img_uint8[dy1:dy2, dx1:dx2]
            H_crop, W_crop = depth_crop.shape

            # 如果裁剪区域太小，直接跳过
            if H_crop < 2 or W_crop < 2:
                continue

            # 取框中心区域，例如中心 50% 区域
            cx1, cx2 = int(W_crop*0.25), int(W_crop*0.75)
            cy1, cy2 = int(H_crop*0.25), int(H_crop*0.75)
            center_crop = depth_crop[cy1:cy2, cx1:cx2]

            # 只考虑非零深度
            center_nonzero = center_crop[center_crop>0]
            if center_nonzero.size == 0:
                continue

            # 使用众数作为目标中心深度
            counts = np.bincount(center_nonzero)
            depth_center = np.argmax(counts)

            # 框内选取与中心深度相近的像素点作为前景
            tolerance = max(2, int(0.1 * depth_center))  # 可调参数，保证近似深度
            fgmask = ((depth_crop > 0) & (np.abs(depth_crop - depth_center) <= tolerance))

            # 绘制前景 mask 到 depth_vis
            depth_vis[dy1:dy2, dx1:dx2][fgmask] = (0, 255, 0)
            # --------------------------------------------------

            # 获取 lidar 对应点
            pts_cam = self.points_cam
            u_all = (-pts_cam[:, 1] * self.fx / pts_cam[:, 0] + self.cx).astype(int)
            v_all = (-pts_cam[:, 2] * self.fy / pts_cam[:, 0] + self.cy).astype(int)
            valid_uv = (u_all >= 0) & (u_all < self.image_width) & (v_all >= 0) & (v_all < self.image_height)
            u_all, v_all = u_all[valid_uv], v_all[valid_uv]
            orig_indices = np.where(self.mask_valid)[0][valid_uv]

            in_rect = (u_all >= dx1) & (u_all < dx2) & (v_all >= dy1) & (v_all < dy2)
            cu, cvv = u_all[in_rect] - dx1, v_all[in_rect] - dy1
            fg_in = fgmask[cvv, cu]
            selected_indices = orig_indices[in_rect][fg_in]
            if selected_indices.size == 0: 
                continue
            selected_points = self.lidar_points[selected_indices]

            if selected_points.shape[0] >= 6:
                clustering = DBSCAN(eps=0.2, min_samples=4).fit(selected_points)
                labels, counts = np.unique(clustering.labels_, return_counts=True)
                valid_labels = labels[labels >= 0]
                if len(valid_labels) == 0: 
                    continue
                largest_label = valid_labels[np.argmax([counts[labels == l][0] for l in valid_labels])]
                mask_largest = clustering.labels_ == largest_label
                points_filtered = selected_points[mask_largest]
            else:
                continue

            center_xyz = np.mean(points_filtered, axis=0)
            T_odom_lidar = self.T_odom_base @ np.linalg.inv(self.create_transform([-0.011, 0.023, 0.480], [math.pi, 0, 0]))
            pt_h = np.hstack((center_xyz, 1.0))
            pt_odom = (T_odom_lidar @ pt_h.T)[:3]

            # z轴角速度过滤
            z_vel = self.odom_twist_z if hasattr(self, "odom_twist_z") else 0.0
            is_filtered = abs(z_vel) > 0.5

            rospy.loginfo(f"[Marker Filter] Class: {cls_name}, Z-vel: {z_vel:.2f}, Filtered: {is_filtered}, "
                        f"Position: ({pt_odom[0]:.2f}, {pt_odom[1]:.2f}, {pt_odom[2]:.2f})")

            # 发布点云（调试用）
            header = rospy.Header()
            header.stamp = rospy.Time.now()
            header.frame_id = "magv/laser_link"
            pc_msg = point_cloud2.create_cloud_xyz32(header, points_filtered.tolist())
            self.pub_cloud.publish(pc_msg)

            # 发布 Marker
            marker = Marker()
            marker.header.frame_id = "odom"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "detected_objects"
            marker.id = hash(cls_name) % 1000
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = float(pt_odom[0])
            marker.pose.position.y = float(pt_odom[1])
            marker.pose.position.z = float(pt_odom[2])
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.7
            marker.scale.y = 0.7
            marker.scale.z = 0.7
            if is_filtered:
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0  # 绿色，过滤掉的
            else:
                marker.color.r = 0.0
                marker.color.g = 0.0
                marker.color.b = 1.0  # 蓝色，保留的
            marker.color.a = 0.8
            marker.lifetime = rospy.Duration(3.5)
            self.pub_marker.publish(marker)

            # 发布 JSON，仅保留未被过滤的数据
            if not is_filtered:
                odom_objects.append({
                    "class": cls_name,
                    "conf": float(conf),
                    "x": float(pt_odom[0]),
                    "y": float(pt_odom[1])
                })

            # 可视化深度图框（红色表示过滤，绿色表示保留）
            color_box = (0, 255, 0) if not is_filtered else (0, 0, 255)
            cv2.rectangle(depth_vis, (dx1, dy1), (dx2, dy2), color_box, 2)
            cv2.putText(depth_vis, f"{cls_name} {conf:.2f}", (dx1, dy1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color_box, 1)

        # 发布带框深度图
        depth_with_boxes_msg = self.bridge.cv2_to_imgmsg(depth_vis, encoding="bgr8")
        self.depth_with_boxes_pub.publish(depth_with_boxes_msg)

        # 发布 JSON
        if odom_objects:
            json_msg = String()
            json_msg.data = json.dumps(odom_objects)
            self.pub_position.publish(json_msg)


    def run(self):
        rospy.spin()


if __name__ == "__main__":
    node = LidarToDepthProcessor()
    node.run()
