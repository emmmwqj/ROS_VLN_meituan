#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Birdseye + YOLO + 世界坐标映射 + RViz Marker 可视化 + 动态里程计
支持多目标检测和展示
"""

import rospy
import cv2
import numpy as np
import math
import json
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import Odometry
import torch
from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.torch_utils import select_device
from utils.augmentations import letterbox
import time


def conpute_H():  # 注：函数名建议修正为compute（拼写规范，原conpute少了'm'）
    """
    手动定义单应性矩阵H（像素坐标 -> 局部世界坐标）
    返回：3x3单应性矩阵H（numpy数组，float32类型）
    """
    # 直接返回手动配置的3x3单应性矩阵（修正原代码的矩阵初始化格式）
    # H = np.array([
    #     [-1.58817336e-03, -9.12972945e-03,  8.50081239e+00],
    #     [-8.95389414e-03, -5.10717630e-04,  4.75567453e+00],
    #     [-1.33487852e-04,  3.68661921e-04,  1.00000000e+00]
    # ], dtype=np.float32)
    
    H = np.array([
        [2.29593601e-03, -1.32489577e-02,  8.99064622e+00],
        [-1.36824099e-02, -1.09483771e-04 , 7.13071596e+00],
        [4.61753338e-04 , 1.19588342e-04 , 1.00000000e+00]
    ], dtype=np.float32)



    # 验证矩阵合法性（可选，用于调试，确保H是3x3且最后一行不为零）
    if H.shape != (3, 3):
        raise ValueError("单应性矩阵H必须是3x3维度！当前维度：", H.shape)
    if np.allclose(H[2], np.zeros(3)):  # 单应性矩阵最后一行不能全为0
        raise ValueError("单应性矩阵H的最后一行不能全为零！")
    
    return H  # 仅保留一次return，返回合法的H矩阵

# ========== 坐标转换函数 ==========
def get_yaw_from_quaternion(q):
    """
    支持 geometry_msgs/Quaternion 或 tuple (w,x,y,z)
    """
    if hasattr(q, "x"):  # ROS Quaternion
        x, y, z, w = q.x, q.y, q.z, q.w
    else:  # tuple
        w, x, y, z = q
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)

def pixel_to_local(cx, cy, H):
    pt = np.array([[[cx, cy]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(pt, H)
    return dst[0][0]  # (X, Y)

def local_to_world(local_xy, robot_pos, robot_yaw):
    lx, ly = local_xy
    wx = robot_pos[0] + lx * np.cos(robot_yaw) - ly * np.sin(robot_yaw)
    wy = robot_pos[1] + lx * np.sin(robot_yaw) + ly * np.cos(robot_yaw)
    return np.array([wx, wy])


class BirdseyeYoloNode:
    def __init__(self):
        rospy.init_node("birdseye_yolo_node", anonymous=False)
        self.bridge = CvBridge()
        self.yolo_model, self.yolo_names, self.yolo_device = self.init_yolo_model()

        # --- 位姿初始化 ---
        self.if_init = False
        self.robot_pos = np.array([0.0, 0.0, 0.0])
        self.robot_yaw = 0.0

         # ========== 参数 ==========
        self.img_size   = int(rospy.get_param("~img_size", 640))
        self.conf_thres = float(rospy.get_param("~conf_thres", 0.25))
        self.iou_thres  = float(rospy.get_param("~iou_thres", 0.45))
        self.H = conpute_H()
        self.M = self.default_M()

        # ========== 发布器 ==========
        self.pub_bird_raw   = rospy.Publisher("/aruco/birdseye/compressed", CompressedImage, queue_size=1)
        self.pub_bird_yolo  = rospy.Publisher("/aruco/birdseye/yolo/compressed", CompressedImage, queue_size=1)
        self.pub_det_json   = rospy.Publisher("/aruco/birdseye/detections", String, queue_size=10)
        self.pub_marker     = rospy.Publisher("/aruco/birdseye/markers", MarkerArray, queue_size=10)

        # ========== 订阅器 ==========
        rospy.Subscriber(
            "/magv/camera/image_compressed/compressed",
            CompressedImage,
            self.image_callback,
            queue_size=1,
            buff_size=2**24,
        )

        rospy.Subscriber(
            "/magv/odometry/gt",
            Odometry,
            self.odom_callback,
            queue_size=1
        )

        rospy.loginfo("Birdseye + YOLO + Odom node started.")

    # -------------------- 默认透视矩阵 --------------------
    @staticmethod
    def default_M():
        # return np.array([
        #     [-2.43936697e-01, -2.19515943e+00,  6.57172809e+02],
        #     [ 1.66095138e-02, -3.25798419e+00,  8.69577251e+02],
        #     [ 2.07060949e-05, -4.23887893e-03,  1.00000000e+00],
        # ], dtype=np.float32)
        return np.array([
            [-2.48254038e-01, -2.16731231e+00,  6.53206569e+02],
            [ 7.84047157e-15, -3.20916085e+00,  8.66398952e+02],
            [ 1.12176916e-17, -4.17394151e-03,  1.00000000e+00],
        ], dtype=np.float32)
    # ------------------------------
    # YOLOv5模型初始化
    # ------------------------------
    def init_yolo_model(self):
        """加载YOLOv5模型并返回模型、类别名称和设备"""
        try:
            # 模型路径（根据实际情况修改）
            weights = rospy.get_param('~yolo_weights', '/catkin_ws/src/yolo/best_mark.pt')
            device = rospy.get_param('~yolo_device', '0')  # '0'表示GPU，''表示CPU
            dnn = False  # 是否使用DNN加速
            
            # 选择设备
            device = select_device(device)
            # 加载模型
            model = DetectMultiBackend(weights, device=device, dnn=dnn)
            # 获取类别名称
            names = model.names
            
            rospy.loginfo(f"YOLOv5模型加载成功（设备：{device}，权重路径：{weights}）")
            return model, names, device
        except Exception as e:
            rospy.logerr(f"YOLOv5模型加载失败：{str(e)}")
            rospy.signal_shutdown("YOLOv5模型加载失败，节点退出")
            return None, None, None

    # ------------------------------
    # YOLOv5图像检测与标注
    # ------------------------------
    def process_image_with_yolo(self, cv_image):
        if self.yolo_model is None:
            return []  # 模型加载失败时返回空列表
        
        # 保存原始图像尺寸
        original_h, original_w = cv_image.shape[:2]
        
        # 图像预处理
        img = letterbox(cv_image, new_shape=640)[0]
        # 获取缩放后的图像尺寸（含填充）
        resized_h, resized_w = img.shape[:2]
        
        # 计算缩放比例（原始尺寸 / 缩放后尺寸）
        scale_w = original_w / resized_w
        scale_h = original_h / resized_h
        
        # 图像格式转换
        img = img.transpose((2, 0, 1))[::-1]
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.yolo_device)
        img = img.float() / 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
        
        # 执行检测
        pred = self.yolo_model(img, augment=False, visualize=False)
        pred = non_max_suppression(pred, conf_thres=self.conf_thres, iou_thres=self.iou_thres)
        
        # 将检测框坐标映射回原始图像尺寸
        restored_pred = []
        for det in pred:  # 遍历每张图像的检测结果
            if len(det):
                # 转换坐标：缩放后坐标 * 缩放比例
                det[:, 0] *= scale_w  # x1
                det[:, 1] *= scale_h  # y1
                det[:, 2] *= scale_w  # x2
                det[:, 3] *= scale_h  # y2
                restored_pred.append(det)
        
        return restored_pred  # 返回复原坐标

    # -------------------- Odom 回调 --------------------
    def odom_callback(self, msg):
        self.if_init = True
        self.robot_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z
        ])
        self.robot_yaw = get_yaw_from_quaternion(msg.pose.pose.orientation)

    # -------------------- 图像回调 --------------------
    def image_callback(self, msg):
        if not self.if_init:
            rospy.logwarn_throttle(5.0, "等待 Odom 初始化...")
            return

        img = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
        bird = cv2.warpPerspective(img, self.M, (img.shape[1], img.shape[0]))

        # 发布原始鸟瞰
        bird_raw_msg = self.bridge.cv2_to_compressed_imgmsg(bird, dst_format="jpeg")
        bird_raw_msg.header.stamp = rospy.Time.now()
        bird_raw_msg.header.frame_id = "birdseye"
        self.pub_bird_raw.publish(bird_raw_msg)

        # YOLO 推理
        preds = self.process_image_with_yolo(bird)

        # 发布 JSON + Marker
        det_list = []
        markers = MarkerArray()
        marker_id = 0  # 用于标记每个目标的唯一ID
        bird_draw = bird.copy()
        for dets in preds:
            for det in dets:
                x1, y1, x2, y2, conf, c = det
                w = x2 - x1
                h = y2 - y1
                aspect_ratio = w / h if h > 0 else 0

                # 判断宽高比是否接近 1
                if 0.8 <= aspect_ratio <= 1.2:  # 可根据需要调整阈值
                    # 合格的正方形框，加入JSON和Marker
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    local_xy = pixel_to_local(cx, cy, self.H)
                    world_xy = local_to_world(local_xy, self.robot_pos[:2], self.robot_yaw)

                    det_list.append({
                        "class": self.yolo_names[int(c)] if self.yolo_names else f"class_{int(c)}",
                        "world": world_xy.tolist(),
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "conf": float(conf),
                        "pixel": [float(cx), float(cy)]   # ✅ 增加像素坐标
                    })


                    # Marker
                    m = Marker()
                    m.header.frame_id = "odom"
                    m.header.stamp = rospy.Time.now()
                    m.id = marker_id
                    marker_id += 1
                    m.type = Marker.SPHERE
                    m.action = Marker.ADD
                    m.pose.position.x = world_xy[0]
                    m.pose.position.y = world_xy[1]
                    m.pose.position.z = 0.1
                    m.scale.x = m.scale.y = m.scale.z = 0.2
                    m.color.r, m.color.g, m.color.b = 0.0, 0.0, 1.0  # 蓝色
                    m.color.a = 0.8
                    markers.markers.append(m)
                else:
                    # 不合格框，只绘制红色框，不加入JSON
                    cv2.rectangle(bird_draw, (int(x1), int(y1)), (int(x2), int(y2)), (0,0,255), 4)


        # 发布检测结果
        det_msg = String()
        det_msg.data = json.dumps(det_list, ensure_ascii=False)
        self.pub_det_json.publish(det_msg)
        self.pub_marker.publish(markers)

        # 发布带框鸟瞰图
        
        for dets in preds:
            for (x1, y1, x2, y2, conf, c) in dets:
                # 绘制边界框
                cv2.rectangle(bird_draw, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                # 绘制中心点
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cv2.circle(bird_draw, (cx, cy), 4, (0, 0, 255), -1)
                # 绘制类别和置信度标签
                class_name = self.yolo_names[int(c)] if self.yolo_names else f"class_{int(c)}"
                label = f"{class_name}: {conf:.2f}"
                cv2.putText(bird_draw, label, (int(x1), int(y1)-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # ====== 降低分辨率 ======
        scale = 0.5   # 缩放比例 (50%)
        bird_draw_resized = cv2.resize(bird_draw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # 转为压缩消息并发布
        bird_yolo_msg = self.bridge.cv2_to_compressed_imgmsg(bird_draw_resized, dst_format="jpeg")
        bird_yolo_msg.header.stamp = rospy.Time.now()
        bird_yolo_msg.header.frame_id = "birdseye"
        self.pub_bird_yolo.publish(bird_yolo_msg)



if __name__ == "__main__":
    try:
        node = BirdseyeYoloNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        cv2.destroyAllWindows()