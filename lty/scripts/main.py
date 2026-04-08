#!/usr/bin/env python3
import rospy
import numpy as np
import cv2
import math
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2, Image
from cv_bridge import CvBridge
import threading

class LidarToDepthProcessor:
    def __init__(self):
        rospy.init_node("lidar_depth_processor", anonymous=True)
        self.bridge = CvBridge()
        self.lock = threading.Lock()

        # 相机参数
        self.image_width = 270
        self.image_height = 180
        horizontal_fov = 2.0
        self.fx = (self.image_width / 2.0) / math.tan(horizontal_fov / 2.0)
        vertical_fov = 2.0 * math.atan(math.tan(horizontal_fov / 2.0) * self.image_height / self.image_width)
        self.fy = (self.image_height / 2.0) / math.tan(vertical_fov / 2.0)
        self.cx = self.image_width / 2.0
        self.cy = self.image_height / 2.0

        # LiDAR -> Camera Transform
        self.T_cam_lidar = self.compute_transform()

        # ROS
        rospy.Subscriber("/magv/scan/3d", PointCloud2, self.lidar_callback, queue_size=1)
        rospy.Subscriber("/camera/color/image_raw", Image, self.image_callback, queue_size=1)
        self.depth_pub = rospy.Publisher("/projected_depth/image_raw", Image, queue_size=1)

        # 缓存
        self.color_image = None
        self.depth_img_uint8 = None

        # 鼠标选择
        self.rect = None
        self.selecting = False
        cv2.namedWindow("Color")
        cv2.setMouseCallback("Color", self.mouse_callback)

    def compute_transform(self):
        def rpy_to_matrix(roll, pitch, yaw):
            Rx = np.array([[1,0,0],[0,math.cos(roll),-math.sin(roll)],[0,math.sin(roll),math.cos(roll)]])
            Ry = np.array([[math.cos(pitch),0,math.sin(pitch)],[0,1,0],[-math.sin(pitch),0,math.cos(pitch)]])
            Rz = np.array([[math.cos(yaw),-math.sin(yaw),0],[math.sin(yaw),math.cos(yaw),0],[0,0,1]])
            return Rz @ Ry @ Rx

        def create_transform(xyz, rpy):
            T = np.eye(4)
            T[:3,:3] = rpy_to_matrix(*rpy)
            T[:3,3] = xyz
            return T

        T_base_lidar = create_transform([-0.011, 0.023, 0.480], [math.pi,0,0])
        T_base_cam = create_transform([0.5,-0.04,0.57], [0,0.314,0])
        return np.linalg.inv(T_base_cam) @ T_base_lidar

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.rect = [(x,y)]
            self.selecting = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.rect.append((x,y))
            self.selecting = False
            print(f"[DEBUG] Selected rect: {self.rect}")
            self.process_selection()

    def image_callback(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self.lock:
            self.color_image = img.copy()
        cv2.imshow("Color", img)
        cv2.waitKey(1)

    def lidar_callback(self, cloud_msg):
        points = np.array(list(pc2.read_points(cloud_msg, field_names=("x","y","z"), skip_nans=True)))
        if points.shape[0]==0:
            return

        pts_h = np.hstack((points, np.ones((points.shape[0],1))))
        pts_cam = (self.T_cam_lidar @ pts_h.T).T[:,:3]
        mask = (pts_cam[:,0]>1e-6) & (pts_cam[:,2]>0.05)
        pts_cam = pts_cam[mask]
        if pts_cam.shape[0]==0:
            return

        X,Y,Z = pts_cam[:,0], pts_cam[:,1], pts_cam[:,2]
        u = (-Y*self.fx/X + self.cx).astype(int)
        v = (-Z*self.fy/X + self.cy).astype(int)
        valid = (u>=0)&(u<self.image_width)&(v>=0)&(v<self.image_height)
        u,v,depth = u[valid], v[valid], X[valid]

        depth_img = np.full((self.image_height,self.image_width),0.0,np.float32)
        depth_img[v,u] = depth

        depth_uint8 = (np.clip(depth_img,0,20)/20*255).astype(np.uint8)
        msg = self.bridge.cv2_to_imgmsg(depth_uint8,"mono8")
        self.depth_pub.publish(msg)

        with self.lock:
            self.depth_img_uint8 = depth_uint8.copy()

    def process_selection(self):
        with self.lock:
            if self.color_image is None or self.depth_img_uint8 is None or self.rect is None:
                print("[DEBUG] No data for processing")
                return
            color_img = self.color_image.copy()
            depth_img = self.depth_img_uint8.copy()

        (x1,y1),(x2,y2) = self.rect
        x1,x2 = sorted([x1,x2])
        y1,y2 = sorted([y1,y2])

        scale_x = self.image_width / color_img.shape[1]
        scale_y = self.image_height / color_img.shape[0]
        dx1,dx2 = int(x1*scale_x), int(x2*scale_x)
        dy1,dy2 = int(y1*scale_y), int(y2*scale_y)

        depth_crop = depth_img[dy1:dy2, dx1:dx2]
        color_crop = color_img[y1:y2, x1:x2]

        # 前景掩码
        fgmask = cv2.createBackgroundSubtractorMOG2().apply(color_crop)
        fgmask = cv2.medianBlur(fgmask,5)
        cv2.imshow("FG", fgmask)
        cv2.waitKey(1)

        mask_points = fgmask>0
        if np.any(mask_points):
            depth_selected = depth_crop.astype(np.float32)/255*20
            xs,ys = np.where(mask_points)
            zs = depth_selected[xs,ys]
            print(f"[DEBUG] Object approx position (depth frame): x={np.mean(xs):.3f}, y={np.mean(ys):.3f}, z={np.mean(zs):.3f}")
        else:
            print("[DEBUG] No foreground points detected in selection.")

if __name__ == "__main__":
    node = LidarToDepthProcessor()
    rospy.spin()
