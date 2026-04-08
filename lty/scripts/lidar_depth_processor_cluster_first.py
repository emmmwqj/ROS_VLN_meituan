#!/usr/bin/env python3
# coding: utf-8

import rospy
import numpy as np
import math
import json
import random
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import PointCloud2, CompressedImage, Image
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs import point_cloud2
from sklearn.cluster import DBSCAN

class LidarToDepthProcessor:
    def __init__(self):
        rospy.init_node("lidar_depth_processor_frustum_cluster", anonymous=True)
        self.bridge = CvBridge()

        # ---------------- camera intrinsics (your original numbers) ----------------
        self.image_width = 270
        self.image_height = 180
        horizontal_fov = 2.0
        self.fx = (self.image_width / 2.0) / math.tan(horizontal_fov / 2.0)
        vertical_fov = 2.0 * math.atan(math.tan(horizontal_fov / 2.0) * self.image_height / self.image_width)
        self.fy = (self.image_height / 2.0) / math.tan(vertical_fov / 2.0)
        self.cx = self.image_width / 2.0
        self.cy = self.image_height / 2.0

        # ---------------- frames (可按需修改) ----------------
        self.camera_frame = rospy.get_param("~camera_frame", "magv/camera_link")
        self.lidar_frame = rospy.get_param("~lidar_frame", "magv/laser_link")
        self.odom_frame = rospy.get_param("~odom_frame", "odom")

        # ---------------- 外参（严格复用你原来逻辑） ----------------
        # lidar -> base
        self.T_base_lidar = self.create_transform([-0.011, 0.023, 0.480], [math.pi, 0, 0])
        # cam -> base
        self.T_base_cam = self.create_transform([0.5, -0.04, 0.57], [0, 0.314, 0])
        # cam <- lidar
        self.T_cam_lidar = np.linalg.inv(self.T_base_cam) @ self.T_base_lidar

        # ---------------- 状态缓存 ----------------
        self.color_image = None
        self.depth_img_uint8 = None
        self.points_cam = None      # points in camera frame (N,3) corresponding to depth image pixels
        self.points_lidar = None    # corresponding points in lidar/base frame (N,3)
        self.clusters = []          # list of clusters with points in camera & lidar frames
        self.T_odom_base = np.eye(4)
        self.odom_twist_z = 0.0

        # ---------------- parameters (可调) ----------------
        self.cluster_eps = rospy.get_param("~cluster_eps", 0.35)          # meters
        self.cluster_min_samples = rospy.get_param("~cluster_min_samples", 4)
        self.match_ratio_threshold = rospy.get_param("~match_ratio_threshold", 0.6)
        self.frustum_depth = rospy.get_param("~frustum_depth", 12.0)      # depth (m) at which to draw frustum far plane
        self.cone_depth_max = rospy.get_param("~cone_depth_max", 12.0)   # max depth to consider

        # ---------------- ROS topics (保持接口不变) ----------------
        rospy.Subscriber("/magv/camera/image_compressed/compressed", CompressedImage, self.image_callback, queue_size=1)
        rospy.Subscriber("/magv/scan/3d", PointCloud2, self.lidar_callback, queue_size=1)
        rospy.Subscriber("/yolo/detections", String, self.detection_callback, queue_size=1)
        rospy.Subscriber("/magv/odometry/gt", Odometry, self.odom_callback, queue_size=1)

        self.pub_cloud = rospy.Publisher("/selected_points", PointCloud2, queue_size=10)
        self.pub_marker = rospy.Publisher("/detected_marker", Marker, queue_size=50)
        self.pub_marker_array = rospy.Publisher("/cluster_markers", MarkerArray, queue_size=1)
        self.pub_cluster_points = rospy.Publisher("/cluster_points_marker", Marker, queue_size=10)
        self.pub_position = rospy.Publisher("/detected_positions", String, queue_size=1)
        self.depth_pub = rospy.Publisher("/projected_depth/image_raw", Image, queue_size=1)
        self.depth_with_boxes_pub = rospy.Publisher("/projected_depth/with_boxes", Image, queue_size=1)

        rospy.loginfo("lidar_depth_processor_frustum_cluster initialized")

    # ---------------- transform helpers ----------------
    def rpy_to_matrix(self, roll, pitch, yaw):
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

    def create_transform(self, xyz, rpy):
        T = np.eye(4)
        T[:3, :3] = self.rpy_to_matrix(*rpy)
        T[:3, 3] = xyz
        return T

    def odom_callback(self, msg):
        self.odom_twist_z = msg.twist.twist.angular.z
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        z = msg.pose.pose.position.z
        q = msg.pose.pose.orientation
        qw, qx, qy, qz = q.w, q.x, q.y, q.z
        R = np.array([
            [1-2*qy*qy-2*qz*qz, 2*qx*qy-2*qz*qw,   2*qx*qz+2*qy*qw],
            [2*qx*qy+2*qz*qw,   1-2*qx*qx-2*qz*qz, 2*qy*qz-2*qx*qw],
            [2*qx*qz-2*qy*qw,   2*qy*qz+2*qx*qw,   1-2*qx*qx-2*qy*qy]
        ])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]
        self.T_odom_base = T

    # ---------------- image callback ----------------
    def image_callback(self, msg):
        try:
            self.color_image = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logwarn(f"image convert failed: {e}")

    # ---------------- lidar callback: cluster first (in camera frame) ----------------
    def lidar_callback(self, cloud_msg):
        # read points (assume x,y,z)
        pts = np.array(list(pc2.read_points(cloud_msg, field_names=("x", "y", "z"), skip_nans=True)))
        if pts.size == 0:
            return

        # basic filter: height and forward
        pts = pts[(pts[:, 2] < 0.40) & (pts[:, 0] > 0.5)]
        if pts.shape[0] == 0:
            self.points_cam = None
            self.points_lidar = None
            self.clusters = []
            return

        # transform lidar->camera: pts are in lidar frame (assumption). Use T_cam_lidar to get camera frame
        pts_h = np.hstack((pts, np.ones((pts.shape[0], 1))))
        pts_cam_all = (self.T_cam_lidar @ pts_h.T).T[:, :3]

        # distance and front filtering in camera frame
        dists = np.linalg.norm(pts_cam_all, axis=1)
        mask = dists > 0.3
        pts = pts[mask]
        pts_cam_all = pts_cam_all[mask]
        if pts_cam_all.shape[0] == 0:
            self.points_cam = None
            self.points_lidar = None
            self.clusters = []
            return

        # fov filter (same as original)
        horizontal_angle = np.arctan2(-pts_cam_all[:, 1], pts_cam_all[:, 0])
        vertical_angle = np.arctan2(-pts_cam_all[:, 2], pts_cam_all[:, 0])
        mask_fov = (np.abs(horizontal_angle) <= 1.0) & (np.abs(vertical_angle) <= 1.0)
        pts_cam = pts_cam_all[mask_fov]
        pts_lidar = pts[mask_fov]
        if pts_cam.shape[0] == 0:
            self.points_cam = None
            self.points_lidar = None
            self.clusters = []
            return

        # project to image and keep valid pixels (so depth image aligns)
        X = pts_cam[:, 0]
        Y = pts_cam[:, 1]
        Z = pts_cam[:, 2]
        u = (-Y * self.fx / X + self.cx).astype(int)
        v = (-Z * self.fy / X + self.cy).astype(int)
        valid_pixel = (u >= 0) & (u < self.image_width) & (v >= 0) & (v < self.image_height)
        if not np.any(valid_pixel):
            self.points_cam = None
            self.points_lidar = None
            self.clusters = []
            return

        u_valid = u[valid_pixel]
        v_valid = v[valid_pixel]
        pts_cam = pts_cam[valid_pixel]
        pts_lidar = pts_lidar[valid_pixel]

        # depth image generation (for visualization)
        depth_img = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        lin_idx = v_valid * self.image_width + u_valid
        np.minimum.at(depth_img.ravel(), lin_idx, X[valid_pixel])
        depth_uint8 = (np.clip(depth_img, 0, 20) / 20 * 255).astype(np.uint8)
        depth_uint8[np.isinf(depth_img)] = 0
        self.depth_img_uint8 = depth_uint8
        try:
            self.depth_pub.publish(self.bridge.cv2_to_imgmsg(depth_uint8, encoding="mono8"))
        except Exception as e:
            rospy.logwarn(f"publish depth failed: {e}")

        # update caches
        self.points_cam = pts_cam          # camera frame (N,3)
        self.points_lidar = pts_lidar      # lidar frame (N,3)

        # DBSCAN clustering in camera frame (so cluster points_cam align with frustum geometry)
        try:
            db = DBSCAN(eps=self.cluster_eps, min_samples=self.cluster_min_samples).fit(self.points_cam)
            labels = db.labels_
        except Exception as e:
            rospy.logwarn(f"DBSCAN failed: {e}")
            labels = np.array([-1] * len(self.points_cam))

        clusters = []
        unique = np.unique(labels)
        for lab in unique:
            if lab == -1:
                continue
            idxs = np.where(labels == lab)[0]
            pts_c = self.points_cam[idxs]
            pts_l = self.points_lidar[idxs]
            centroid_lidar = np.mean(pts_l, axis=0)
            clusters.append({
                'label': int(lab),
                'indices': idxs,
                'points_cam': pts_c,       # camera frame
                'points_lidar': pts_l,     # lidar frame
                'centroid_lidar': centroid_lidar
            })
        self.clusters = clusters

        # publish cluster visualizations
        self.publish_cluster_markers_and_points()

    # ---------------- cluster visualization ----------------
    def publish_cluster_markers_and_points(self):
        # publish centroid spheres (MarkerArray) in odom
        marray = MarkerArray()
        marker_id = 0
        for cl in self.clusters:
            cen_l = cl['centroid_lidar']
            # transform centroid_lidar -> odom: T_odom_lidar = T_odom_base @ inv(T_base_lidar)
            T_odom_lidar = self.T_odom_base @ np.linalg.inv(self.T_base_lidar)
            cen_h = np.hstack((cen_l, 1.0))
            cen_odom = (T_odom_lidar @ cen_h.T)[:3]

            mk = Marker()
            mk.header.frame_id = self.odom_frame
            mk.header.stamp = rospy.Time.now()
            mk.ns = "cluster_centroids"
            mk.id = marker_id
            mk.type = Marker.SPHERE
            mk.action = Marker.ADD
            mk.pose.position.x = float(cen_odom[0])
            mk.pose.position.y = float(cen_odom[1])
            mk.pose.position.z = float(cen_odom[2])
            mk.pose.orientation.w = 1.0
            mk.scale.x = 0.28; mk.scale.y = 0.28; mk.scale.z = 0.28
            mk.color.r = 1.0; mk.color.g = 0.0; mk.color.b = 0.0; mk.color.a = 0.9
            mk.lifetime = rospy.Duration(1.0)
            marray.markers.append(mk)
            marker_id += 1

            # cluster points as POINTS marker in odom
            pts_mk = Marker()
            pts_mk.header.frame_id = self.odom_frame
            pts_mk.header.stamp = rospy.Time.now()
            pts_mk.ns = "cluster_points"
            pts_mk.id = marker_id
            pts_mk.type = Marker.POINTS
            pts_mk.action = Marker.ADD
            pts_mk.scale.x = 0.06; pts_mk.scale.y = 0.06
            rcol, gcol, bcol = random.random(), random.random(), random.random()
            pts_mk.color.r = rcol; pts_mk.color.g = gcol; pts_mk.color.b = bcol; pts_mk.color.a = 0.9
            pts_mk.lifetime = rospy.Duration(1.0)

            T_odom_lidar = self.T_odom_base @ np.linalg.inv(self.T_base_lidar)
            for p in cl['points_lidar']:
                ph = np.hstack((p, 1.0))
                p_odom = (T_odom_lidar @ ph.T)[:3]
                pt = Point()
                pt.x, pt.y, pt.z = float(p_odom[0]), float(p_odom[1]), float(p_odom[2])
                pts_mk.points.append(pt)
            # publish cluster points marker (each cluster separately)
            try:
                self.pub_cluster_points.publish(pts_mk)
            except Exception as e:
                rospy.logwarn(f"publish cluster points failed: {e}")
            marker_id += 1

        # publish centroid array
        try:
            self.pub_marker_array.publish(marray)
        except Exception as e:
            rospy.logwarn(f"publish centroid MarkerArray failed: {e}")

    # ---------------- camera geometry helpers ----------------
    def cam_ray_from_pixel(self, u, v):
        """
        反投影像素 (u,v) 到相机系方向（单位向量）。
        注意：我们与原投影公式一致： u = -Y*fx/X + cx, v = -Z*fy/X + cy, X forward
        反投影方向 ~ (1, -(u-cx)/fx, -(v-cy)/fy)
        """
        vx = 1.0
        vy = -(u - self.cx) / self.fx
        vz = -(v - self.cy) / self.fy
        vec = np.array([vx, vy, vz], dtype=float)
        n = np.linalg.norm(vec)
        if n == 0:
            return vec
        return vec / n

    def bbox_to_frustum_rays(self, bbox, depth=None):
        """
        bbox: [x1,y1,x2,y2] in original color image coordinates
        returns 4 rays (corner directions, unit vectors) and the center ray and half_angle
        Also returns scaled pixel coords in camera image scale (dx1..)
        """
        x1, y1, x2, y2 = bbox
        # scale color image bbox -> camera image scale
        if self.color_image is not None:
            Hc, Wc = self.color_image.shape[:2]
        else:
            Hc, Wc = self.image_height, self.image_width
        scale_x = self.image_width / float(Wc)
        scale_y = self.image_height / float(Hc)
        dx1 = int(max(0, min(self.image_width - 1, x1 * scale_x)))
        dx2 = int(max(1, min(self.image_width, x2 * scale_x)))
        dy1 = int(max(0, min(self.image_height - 1, y1 * scale_y)))
        dy2 = int(max(1, min(self.image_height, y2 * scale_y)))
        if dx2 <= dx1 or dy2 <= dy1:
            return None

        # compute center ray
        uc = (dx1 + dx2) / 2.0
        vc = (dy1 + dy2) / 2.0
        center_ray = self.cam_ray_from_pixel(uc, vc)

        # corners rays and compute half-angle
        corners = [(dx1, dy1), (dx2 - 1, dy1), (dx2 - 1, dy2 - 1), (dx1, dy2 - 1)]
        corner_rays = []
        angles = []
        for (ux, vy) in corners:
            r = self.cam_ray_from_pixel(ux, vy)
            corner_rays.append(r)
            cosang = np.clip(np.dot(center_ray, r), -1.0, 1.0)
            angles.append(math.acos(cosang))
        half_angle = max(angles) if angles else math.radians(5.0)
        half_angle = min(half_angle, math.radians(60.0))

        return {
            'center_ray': center_ray,
            'corner_rays': corner_rays,
            'half_angle': half_angle,
            'dx1': dx1, 'dy1': dy1, 'dx2': dx2, 'dy2': dy2
        }

    def points_in_frustum_mask(self, pts_cam, center_ray, half_angle, dx1, dy1, dx2, dy2, depth_max=None):
        """
        更严格的判断：点既要在半角内 (angle test)，又要投影回像素位于 bbox 内 (projection test)，并在 depth range 内
        pts_cam: (N,3) in camera frame
        """
        if pts_cam is None or pts_cam.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        norms = np.linalg.norm(pts_cam, axis=1)
        valid = norms > 1e-6
        mask = np.zeros(len(pts_cam), dtype=bool)
        if not np.any(valid):
            return mask
        dirs = pts_cam[valid] / norms[valid][:, None]
        cosang = dirs.dot(center_ray)
        cos_half = math.cos(half_angle)
        ang_mask = cosang >= cos_half

        # projection to pixel
        X = pts_cam[:, 0]
        Y = pts_cam[:, 1]
        Z = pts_cam[:, 2]
        u = (-Y * self.fx / X + self.cx)
        v = (-Z * self.fy / X + self.cy)
        proj_mask = (u >= dx1) & (u < dx2) & (v >= dy1) & (v < dy2)

        # depth_ok
        depth_ok = np.ones(len(pts_cam), dtype=bool)
        if depth_max is not None:
            depth_ok = (X > 0) & (X <= depth_max)

        combined = np.zeros(len(pts_cam), dtype=bool)
        # set combined for valid indices
        iv = np.where(valid)[0]
        combined[iv] = ang_mask & proj_mask[iv] & depth_ok[iv]

        return combined

    # ---------------- frustum visualization (in camera frame) ----------------
    def publish_frustum_marker(self, bbox, marker_id=0, duration=1.0):
        fr = self.bbox_to_frustum_rays(bbox, depth=self.frustum_depth)
        if fr is None:
            return
        # compute 3D far plane points in camera frame at frustum_depth
        corners = [(fr['dx1'], fr['dy1']), (fr['dx2'] - 1, fr['dy1']), (fr['dx2'] - 1, fr['dy2'] - 1), (fr['dx1'], fr['dy2'] - 1)]
        far_points_cam = []
        for (u, v) in corners:
            ray = self.cam_ray_from_pixel(u, v)
            pt_cam = ray * self.frustum_depth
            far_points_cam.append(pt_cam)

        # construct LINE_LIST marker in camera frame
        mk = Marker()
        mk.header.frame_id = self.camera_frame   # publish in camera frame to align with camera view
        mk.header.stamp = rospy.Time.now()
        mk.ns = "camera_frustums"
        mk.id = marker_id
        mk.type = Marker.LINE_LIST
        mk.action = Marker.ADD
        mk.scale.x = 0.01
        mk.color.r = 0.0; mk.color.g = 1.0; mk.color.b = 1.0; mk.color.a = 0.95
        mk.lifetime = rospy.Duration(duration)
        mk.points = []

        # camera origin
        origin = np.array([0.0, 0.0, 0.0])
        # origin->each far corner
        for p in far_points_cam:
            pt1 = Point(); pt1.x, pt1.y, pt1.z = float(origin[0]), float(origin[1]), float(origin[2])
            pt2 = Point(); pt2.x, pt2.y, pt2.z = float(p[0]), float(p[1]), float(p[2])
            mk.points.append(pt1); mk.points.append(pt2)
        # edges on far plane
        for i in range(len(far_points_cam)):
            p1 = far_points_cam[i]; p2 = far_points_cam[(i + 1) % len(far_points_cam)]
            pt1 = Point(); pt1.x, pt1.y, pt1.z = float(p1[0]), float(p1[1]), float(p1[2])
            pt2 = Point(); pt2.x, pt2.y, pt2.z = float(p2[0]), float(p2[1]), float(p2[2])
            mk.points.append(pt1); mk.points.append(pt2)

        # publish marker (note: no TF used — RViz must have camera_frame defined or TF between camera_frame and odom)
        self.pub_marker.publish(mk)

    def bbox_overlap_ratio(self, b1, b2):
        # b1, b2 = [x1, y1, x2, y2]
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0
        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        # 这里用交集 / min(area1, area2) 来衡量“重复度”
        return inter_area / float(min(area1, area2))

    # ---------------- detection callback: use clusters + frustum matching ----------------
    def detection_callback(self, msg):
        if self.points_cam is None or self.depth_img_uint8 is None:
            return
        try:
            detections = json.loads(msg.data)
        except Exception as e:
            rospy.logwarn(f"parse detection JSON failed: {e}")
            return

        depth_vis = cv2.cvtColor(self.depth_img_uint8, cv2.COLOR_GRAY2BGR)
        odom_objects = []
        marker_id = 0
        
        ignore_indices = set()
        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                b1 = detections[i].get("bbox", [0, 0, 0, 0])
                b2 = detections[j].get("bbox", [0, 0, 0, 0])
                if len(b1) == 4 and len(b2) == 4:
                    overlap = self.bbox_overlap_ratio(b1, b2)
                    if overlap > 0.7:
                        ignore_indices.add(i)
                        ignore_indices.add(j)
        # 过滤掉要忽略的框
        filtered_detections = [det for idx, det in enumerate(detections) if idx not in ignore_indices]

        for det in filtered_detections:
            cls_name = det.get("class", "")
            bbox = det.get("bbox", [0, 0, 0, 0])
            conf = det.get("conf", 0.0)
            if len(bbox) != 4:
                continue

            # build frustum info
            fr = self.bbox_to_frustum_rays(bbox)
            if fr is None:
                continue
            center_ray = fr['center_ray']
            half_angle = fr['half_angle']
            dx1, dy1, dx2, dy2 = fr['dx1'], fr['dy1'], fr['dx2'], fr['dy2']

            # draw bbox on depth_vis (green = default, will change later if unmatched)
            cv2.rectangle(depth_vis, (dx1, dy1), (dx2, dy2), (0, 255, 0), 2)
            cv2.putText(depth_vis, f"{cls_name} {conf:.2f}", (dx1, max(10, dy1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            # scan clusters and find best match by ratio of cluster points inside frustum
            best_cluster = None
            best_ratio = 0.0
            for cl in self.clusters:
                pts_cam_cluster = cl['points_cam']
                if pts_cam_cluster is None or pts_cam_cluster.shape[0] == 0:
                    continue
                mask = self.points_in_frustum_mask(
                    pts_cam_cluster, center_ray, half_angle,
                    dx1, dy1, dx2, dy2, depth_max=self.cone_depth_max
                )
                num_in = int(np.sum(mask))
                ratio = float(num_in) / float(pts_cam_cluster.shape[0])
                rospy.logdebug(f"det={cls_name} lab={cl['label']} size={pts_cam_cluster.shape[0]} in={num_in} ratio={ratio:.3f}")
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_cluster = cl

            # 默认 unmatched
            matched = False
            
            if cls_name == "tree":
                threshold = self.match_ratio_threshold * 0.5   # 降低一半，或者写成固定值，比如 0.3
            else:
                threshold = self.match_ratio_threshold

            if best_cluster is not None and best_ratio >= threshold:
                matched = True
                # publish matched cluster points (lidar frame)
                try:
                    header = rospy.Header()
                    header.stamp = rospy.Time.now()
                    header.frame_id = self.lidar_frame
                    pc_msg = point_cloud2.create_cloud_xyz32(header, best_cluster['points_lidar'].tolist())
                    self.pub_cloud.publish(pc_msg)
                except Exception as e:
                    rospy.logwarn(f"publish selected cloud failed: {e}")

                # compute centroid in odom
                center_xyz = best_cluster['centroid_lidar']
                pt_h = np.hstack((center_xyz, 1.0))
                T_odom_lidar = self.T_odom_base @ np.linalg.inv(self.T_base_lidar)
                pt_odom = (T_odom_lidar @ pt_h.T)[:3]

                # 角速度过滤
                z_vel = self.odom_twist_z if hasattr(self, "odom_twist_z") else 0.0
                is_filtered = abs(z_vel) > 0.5

                rospy.loginfo(f"[Match] class={cls_name} ratio={best_ratio:.2f} zvel={z_vel:.2f} filtered={is_filtered} pos=({pt_odom[0]:.2f},{pt_odom[1]:.2f},{pt_odom[2]:.2f})")

                # publish matched marker (sphere) in odom
                mk = Marker()
                mk.header.frame_id = self.odom_frame
                mk.header.stamp = rospy.Time.now()
                mk.ns = "matched_clusters"
                mk.id = marker_id
                mk.type = Marker.SPHERE
                mk.action = Marker.ADD
                mk.pose.position.x = float(pt_odom[0])
                mk.pose.position.y = float(pt_odom[1])
                mk.pose.position.z = float(pt_odom[2])
                mk.pose.orientation.w = 1.0
                mk.scale.x = 0.6; mk.scale.y = 0.6; mk.scale.z = 0.6
                mk.color.r = 0.0; mk.color.g = 0.0; mk.color.b = 1.0; mk.color.a = 0.8
                mk.lifetime = rospy.Duration(2.0)
                self.pub_marker.publish(mk)
                marker_id += 1

                # 只有未过滤的才发布到 JSON
                if not is_filtered:
                    odom_objects.append({
                        "class": cls_name,
                        "conf": float(conf),
                        "x": float(pt_odom[0]),
                        "y": float(pt_odom[1])
                    })
            else:
                # 未匹配：改红框，不发布任何 cluster/marker/json
                cv2.rectangle(depth_vis, (dx1, dy1), (dx2, dy2), (0, 0, 255), 2)
                cv2.putText(depth_vis, f"{cls_name} (no match)", (dx1, max(10, dy1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

            # 始终发布 frustum marker（用于对齐可视化）
            try:
                self.publish_frustum_marker(bbox, marker_id=marker_id, duration=1.0)
                marker_id += 1
            except Exception as e:
                rospy.logwarn(f"publish_frustum_marker failed: {e}")

        # 发布带框深度图
        try:
            self.depth_with_boxes_pub.publish(self.bridge.cv2_to_imgmsg(depth_vis, encoding="bgr8"))
        except Exception as e:
            rospy.logwarn(f"publish annotated depth failed: {e}")

        # 发布 JSON（仅 matched + 未过滤）
        if odom_objects:
            json_msg = String()
            json_msg.data = json.dumps(odom_objects)
            self.pub_position.publish(json_msg)


    def run(self):
        rospy.spin()


if __name__ == "__main__":
    node = LidarToDepthProcessor()
    node.run()
