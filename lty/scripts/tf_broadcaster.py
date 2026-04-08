#!/usr/bin/env python3
import rospy
import tf2_ros
import tf.transformations as tft
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry

class MagvTFPublisher:
    def __init__(self):
        rospy.init_node("magv_tf_publisher", anonymous=True)

        # TF 广播器
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()
        self.static_broadcaster = tf2_ros.StaticTransformBroadcaster()

        # 订阅里程计
        self.odom_sub = rospy.Subscriber("/magv/odometry/gt", Odometry, self.odom_callback)

        # 发布静态 TF
        self.publish_static_tfs()

        rospy.loginfo("TF Publisher Node started")

    def publish_static_tfs(self):
        """发布静态TF：Livox、Laser、Camera、map->odom"""
        transforms = []

        # base_link -> laser_livox
        tf_livox = TransformStamped()
        tf_livox.header.stamp = rospy.Time(0)  # 静态 TF 永久有效
        tf_livox.header.frame_id = "magv/base_link"
        tf_livox.child_frame_id = "magv/laser_livox"
        tf_livox.transform.translation.x = -0.011
        tf_livox.transform.translation.y = 0.023
        tf_livox.transform.translation.z = 0.480
        q = tft.quaternion_from_euler(3.1416, 0, 0)
        tf_livox.transform.rotation.x = q[0]
        tf_livox.transform.rotation.y = q[1]
        tf_livox.transform.rotation.z = q[2]
        tf_livox.transform.rotation.w = q[3]
        transforms.append(tf_livox)

        # base_link -> laser_link（与 laser_livox 重合）
        tf_laser_link = TransformStamped()
        tf_laser_link.header.stamp = rospy.Time(0)
        tf_laser_link.header.frame_id = "magv/base_link"
        tf_laser_link.child_frame_id = "magv/laser_link"
        tf_laser_link.transform.translation.x = -0.011
        tf_laser_link.transform.translation.y = 0.023
        tf_laser_link.transform.translation.z = 0.480
        tf_laser_link.transform.rotation.x = q[0]
        tf_laser_link.transform.rotation.y = q[1]
        tf_laser_link.transform.rotation.z = q[2]
        tf_laser_link.transform.rotation.w = q[3]
        transforms.append(tf_laser_link)

        # base_link -> camera_rgb_optical_frame
        tf_camera = TransformStamped()
        tf_camera.header.stamp = rospy.Time(0)
        tf_camera.header.frame_id = "magv/base_link"
        tf_camera.child_frame_id = "magv/camera_rgb_optical_frame"
        tf_camera.transform.translation.x = 0.5
        tf_camera.transform.translation.y = -0.04
        tf_camera.transform.translation.z = 0.57
        q_cam = tft.quaternion_from_euler(0, 0.314, 0)
        tf_camera.transform.rotation.x = q_cam[0]
        tf_camera.transform.rotation.y = q_cam[1]
        tf_camera.transform.rotation.z = q_cam[2]
        tf_camera.transform.rotation.w = q_cam[3]
        transforms.append(tf_camera)

        # map -> odom (恒等变换)
        tf_map_odom = TransformStamped()
        tf_map_odom.header.stamp = rospy.Time(0)
        tf_map_odom.header.frame_id = "map"
        tf_map_odom.child_frame_id = "odom"
        tf_map_odom.transform.translation.x = 0.0
        tf_map_odom.transform.translation.y = 0.0
        tf_map_odom.transform.translation.z = 0.0
        tf_map_odom.transform.rotation.x = 0.0
        tf_map_odom.transform.rotation.y = 0.0
        tf_map_odom.transform.rotation.z = 0.0
        tf_map_odom.transform.rotation.w = 1.0
        transforms.append(tf_map_odom)

        # 发送静态 TF
        self.static_broadcaster.sendTransform(transforms)
        rospy.loginfo("Static TFs published: map->odom, Livox, LaserLink, Camera")

    def odom_callback(self, msg):
        """动态发布 odom -> base_link"""
        tf_odom_base = TransformStamped()
        tf_odom_base.header.stamp = msg.header.stamp
        tf_odom_base.header.frame_id = "odom"
        tf_odom_base.child_frame_id = "magv/base_link"
        tf_odom_base.transform.translation.x = msg.pose.pose.position.x
        tf_odom_base.transform.translation.y = msg.pose.pose.position.y
        tf_odom_base.transform.translation.z = msg.pose.pose.position.z
        tf_odom_base.transform.rotation = msg.pose.pose.orientation
        self.tf_broadcaster.sendTransform(tf_odom_base)

if __name__ == "__main__":
    try:
        node = MagvTFPublisher()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
