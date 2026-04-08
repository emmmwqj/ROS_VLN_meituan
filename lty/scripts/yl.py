#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
import json
import time
import torch
from cv_bridge import CvBridge
from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.torch_utils import select_device
from utils.augmentations import letterbox

# ========== 配置 ==========
IMG_SIZE = 640
CONF_THRES = 0.35
IOU_THRES = 0.45
CLASS_NAMES = ["trash","bench","billboard","tree","tractor","barrel","fire","cone"]
MIN_BOX_SIZE = {
    "trash": (0.01, 0.08),    # 宽0.02*W，高0.02*H
    "bench": (0.08, 0.01),
    "billboard": (0.01, 0.08),
    "tree": (0.01, 0.08),
    "tractor": (0.1, 0.01),
    "barrel": (0.01, 0.08),
    "fire": (0.01, 0.05),
    "cone": (0.01, 0.04)
}

class YoloRosNode:
    def __init__(self):
        rospy.init_node("yolo_onnx_node", anonymous=False)

        self.bridge = CvBridge()

        self.yolo_model, self.yolo_names, self.yolo_device = self.init_yolo_model()

        # 发布器
        self.pub_result = rospy.Publisher("/yolo/detections", String, queue_size=10)  # 框坐标信息
        self.pub_viz = rospy.Publisher("/yolo/image/compressed", CompressedImage, queue_size=1)
        
        # 订阅器
        rospy.Subscriber("/magv/camera/image_compressed/compressed", CompressedImage, self.image_callback, queue_size=1)

        rospy.loginfo("YOLO ONNX ROS node started.")

    def draw(self, img, kept_preds, filtered_preds=None):
        """
        绘制检测框
        :param img: 原始图像
        :param kept_preds: 保留的检测框列表（绿色框）
        :param filtered_preds: 被过滤掉的检测框列表（红色框，可选）
        """
        # 绘制保留的框（绿色）
        for dets in kept_preds:
            for det in dets:
                cv2.rectangle(
                    img,
                    (int(det[0]), int(det[1])),
                    (int(det[2]), int(det[3])),
                    (0, 255, 0),  # 绿色
                    2
                )
                label = f"{CLASS_NAMES[int(det[5])]}:{det[4]:.2f}"
                cv2.putText(
                    img,
                    label,
                    (int(det[0]), int(det[1]) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),  # 红色文本
                    1
                )

        # 绘制被过滤掉的框（红色）
        if filtered_preds:
            for dets in filtered_preds:
                for det in dets:
                    cv2.rectangle(
                        img,
                        (int(det[0]), int(det[1])),
                        (int(det[2]), int(det[3])),
                        (0, 0, 255),  # 红色
                        2
                    )
                    label = f"{CLASS_NAMES[int(det[5])]}:{det[4]:.2f}"
                    cv2.putText(
                        img,
                        label,
                        (int(det[0]), int(det[1]) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1
                    )

        return img


    def init_yolo_model(self):
        """加载YOLOv5模型并返回模型、类别名称和设备"""
        try:
            # 模型路径（根据实际情况修改）
            weights = rospy.get_param('~yolo_weights', '/catkin_ws/src/yolo/best_obj.pt')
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

    def process_image_with_yolo(self, cv_image):
        if self.yolo_model is None:
            return [], []  # 返回两个列表
        
        original_h, original_w = cv_image.shape[:2]
        img = letterbox(cv_image, new_shape=640)[0]
        resized_h, resized_w = img.shape[:2]
        scale_w = original_w / resized_w
        scale_h = original_h / resized_h
        img = img.transpose((2,0,1))[::-1]
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.yolo_device)
        img = img.float() / 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        pred = self.yolo_model(img, augment=False, visualize=False)
        pred = non_max_suppression(pred, conf_thres=CONF_THRES, iou_thres=IOU_THRES)

        restored_pred = []
        for det in pred:
            if len(det):
                det[:,0] *= scale_w
                det[:,1] *= scale_h
                det[:,2] *= scale_w
                det[:,3] *= scale_h
                restored_pred.append(det)

        kept_pred = []
        filtered_out_pred = []
        for det in restored_pred:
            keep_idx = []
            filter_idx = []
            for i in range(det.shape[0]):
                cls_name = CLASS_NAMES[int(det[i,5])]
                min_w_ratio, min_h_ratio = MIN_BOX_SIZE.get(cls_name, (0,0))
                w = det[i,2] - det[i,0]
                h = det[i,3] - det[i,1]
                if w >= min_w_ratio * original_w and h >= min_h_ratio * original_h:
                    keep_idx.append(i)
                else:
                    filter_idx.append(i)
            if keep_idx:
                kept_pred.append(det[keep_idx])
            if filter_idx:
                filtered_out_pred.append(det[filter_idx])
        
        return kept_pred, filtered_out_pred

    def image_callback(self, msg):
        img = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
        kept_preds, filtered_preds = self.process_image_with_yolo(img)

        
        # 修改：收集所有检测到的目标
        detections_list = []
        for dets in kept_preds:  # 遍历图像的检测结果
            for det in dets:  # 遍历每个目标
                cls_name = CLASS_NAMES[int(det[5])]
                conf = float(det[4])

                # === 新增 cone 特殊过滤逻辑 ===
                if cls_name == "cone" and conf < 0.6:
                    continue  # 忽略置信度小于 0.6 的 cone
                if cls_name == "tractor" and conf < 0.6:
                    continue  # 忽略置信度小于 0.6 的 cone
                detections_list.append({
                    "class": cls_name,  # 类别名称
                    "bbox": [int(det[0]), int(det[1]), int(det[2]), int(det[3])],  # 边界框坐标
                    "conf": conf  # 置信度
                })

        # 发布检测结果
        det_msg = String()
        det_msg.data = json.dumps(detections_list)
        self.pub_result.publish(det_msg)

        # 可视化图像发布
        img_draw = self.draw(img.copy(), kept_preds, filtered_preds)

        # === 新增：缩放图像，降低分辨率 ===
        scale = 0.5  # 压缩比例，比如 0.5 就是缩小一半
        h, w = img_draw.shape[:2]
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = cv2.resize(img_draw, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 转换并发布
        img_msg = self.bridge.cv2_to_compressed_imgmsg(img_resized, dst_format="jpeg")
        self.pub_viz.publish(img_msg)



if __name__=="__main__":
    try:
        node=YoloRosNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
