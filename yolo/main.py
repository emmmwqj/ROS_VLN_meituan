#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import cv2
import numpy as np
import argparse
import time
from pathlib import Path

# ========== 配置 ==========
IMG_SIZE = 640  # 模型输入大小
CONF_THRES = 0.25
IOU_THRES = 0.45
# 8 分类：按你的数据集顺序填入
CLASS_NAMES = [
    "class0", "class1", "class2", "class3",
    "class4", "class5", "class6", "class7"
]

# ========== 工具函数 ==========
def letterbox(im, new_shape=640, color=(114, 114, 114)):
    """保持纵横比缩放到 new_shape，并做左右/上下填充（YOLO 风格）"""
    shape = im.shape[:2]  # h, w
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # w, h
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)

def scale_coords(box, ratio, dwdh):
    """将预测框从 640×640（含填充）坐标映射回原图"""
    dw, dh = dwdh
    x1, y1, x2, y2 = box
    x1 = (x1 - dw) / ratio
    x2 = (x2 - dw) / ratio
    y1 = (y1 - dh) / ratio
    y2 = (y2 - dh) / ratio
    return np.array([x1, y1, x2, y2])

def xywh2xyxy(x):
    """cx, cy, w, h -> x1, y1, x2, y2"""
    y = np.zeros_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y

def load_net(onnx_path, use_cuda=True):
    net = cv2.dnn.readNetFromONNX(onnx_path)
    if use_cuda and cv2.cuda.getCudaEnabledDeviceCount() > 0:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
        print("[INFO] 使用 CUDA FP16 推理")
    else:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("[INFO] 使用 CPU 推理")
    return net

def postprocess(output, conf_thres, iou_thres, img_shape_info):
    """
    通用 YOLOv5/v8 ONNX 输出后处理：
    - v5: [1, N, 5+nc]，例如 [1, 25200, 5+nc]
    - v8: [1, 84, 8400]（通用形状 [1, 4+nc, N]）
    """
    ratio, dwdh, orig_shape = img_shape_info
    h0, w0 = orig_shape[:2]

    if isinstance(output, (list, tuple)):
        output = output[0]
    out = output.squeeze()

    # 统一为 [N, 5+nc]（x,y,w,h,obj,cls...）格式
    if out.ndim == 2 and out.shape[1] >= 5:
        # 可能是 v5 风格 [N, 5+nc]
        pred = out
    else:
        # 可能是 v8 风格 [C, N] 或 [1, C, N]
        if out.ndim == 3:
            out = out[0]  # [C, N]
        if out.shape[0] < out.shape[1]:
            out = out.transpose(1, 0)  # [N, C]
        # 假设前 4 是 box，后面是各类别分数（v8 没有 obj 概率）
        # 我们构造 obj=1，等价用各类分数直接做阈值
        boxes = out[:, :4]
        cls_scores = out[:, 4:]
        obj = np.ones((out.shape[0], 1), dtype=out.dtype)
        pred = np.hstack([boxes, obj, cls_scores])

    # 过滤置信度
    boxes = pred[:, :4]
    obj_conf = pred[:, 4:5]
    cls_conf = pred[:, 5:]

    # 类别与总置信度
    class_ids = np.argmax(cls_conf, axis=1)
    class_scores = cls_conf[np.arange(cls_conf.shape[0]), class_ids]
    scores = class_scores * obj_conf.squeeze()

    mask = scores >= conf_thres
    boxes = boxes[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    if boxes.shape[0] == 0:
        return []

    # v5 是 xywh，v8 多为 xywh；如果是 x1y1x2y2，请根据导出方式调整
    # 这里默认 xywh，若发现框异常可切换为直接当作 x1y1x2y2 使用
    xyxy = xywh2xyxy(boxes.copy())

    # NMS（在 640 坐标系里做）
    indices = cv2.dnn.NMSBoxes(
        bboxes=xyxy.tolist(),
        scores=scores.tolist(),
        score_threshold=conf_thres,
        nms_threshold=iou_thres
    )
    if len(indices) == 0:
        return []

    indices = np.array(indices).reshape(-1)

    results = []
    for i in indices:
        x1, y1, x2, y2 = xyxy[i]
        # 映射回原图
        x1, y1, x2, y2 = scale_coords([x1, y1, x2, y2], ratio, dwdh)
        # 裁剪到图像尺寸
        x1 = int(max(0, min(w0 - 1, x1)))
        y1 = int(max(0, min(h0 - 1, y1)))
        x2 = int(max(0, min(w0 - 1, x2)))
        y2 = int(max(0, min(h0 - 1, y2)))
        results.append((x1, y1, x2, y2, float(scores[i]), int(class_ids[i])))
    return results

def draw_detections(im, detections, class_names):
    for (x1, y1, x2, y2, conf, cls_id) in detections:
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{class_names[cls_id] if cls_id < len(class_names) else cls_id}: {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_label = max(y1, th + 3)
        cv2.rectangle(im, (x1, y_label - th - 3), (x1 + tw + 4, y_label + 3), (0, 255, 0), -1)
        cv2.putText(im, label, (x1 + 2, y_label), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return im

def infer_one_image(net, img_bgr):
    # 预处理
    img_l, ratio, dwdh = letterbox(img_bgr, IMG_SIZE)
    blob = cv2.dnn.blobFromImage(img_l, 1/255.0, (IMG_SIZE, IMG_SIZE), swapRB=True, crop=False)
    net.setInput(blob)

    # 推理
    t0 = time.time()
    out = net.forward()
    infer_ms = (time.time() - t0) * 1000

    # 后处理
    dets = postprocess(out, CONF_THRES, IOU_THRES, (ratio, dwdh, img_bgr.shape))
    return dets, infer_ms

# ========== 主流程 ==========
def run(onnx_path, source, webcam=False, save_dir=None, use_cuda=True):
    net = load_net(onnx_path, use_cuda=use_cuda)

    if webcam:
        cap = cv2.VideoCapture(0 if source is None else int(source))
        assert cap.isOpened(), "无法打开摄像头/视频源"
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            dets, t = infer_one_image(net, frame)
            vis = draw_detections(frame.copy(), dets, CLASS_NAMES)
            fps = 1000.0 / max(t, 1e-3)
            cv2.putText(vis, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.imshow("YOLO-ONNX-OpenCV", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    p = Path(source)
    paths = []
    if p.is_dir():
        exts = (".jpg", ".jpeg", ".png", ".bmp")
        paths = [x for x in p.rglob("*") if x.suffix.lower() in exts]
    else:
        paths = [p]

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    for img_path in paths:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] 无法读取: {img_path}")
            continue
        dets, t = infer_one_image(net, img)
        vis = draw_detections(img.copy(), dets, CLASS_NAMES)
        cv2.putText(vis, f"Infer: {t:.1f} ms", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        if save_dir:
            out_path = Path(save_dir) / img_path.name
            cv2.imwrite(str(out_path), vis)
            print(f"[OK] {img_path.name} -> {out_path}  检测到 {len(dets)} 个目标")
        else:
            cv2.imshow("YOLO-ONNX-OpenCV", vis)
            cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="ONNX 模型路径")
    parser.add_argument("--source", type=str, default="", help="图片/文件夹路径；配合 --webcam 使用摄像头索引")
    parser.add_argument("--webcam", action="store_true", help="使用摄像头/视频流")
    parser.add_argument("--save-dir", type=str, default="", help="可选：保存可视化结果目录")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = parser.parse_args()

    run(
        onnx_path=args.model,
        source=args.source if args.source else None,
        webcam=args.webcam,
        save_dir=args.save_dir if args.save_dir else None,
        use_cuda=not args.cpu
    )
