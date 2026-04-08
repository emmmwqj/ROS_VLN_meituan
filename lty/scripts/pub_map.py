#!/usr/bin/env python3
import rospy
import tf
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
import tf2_ros

class MapTfPublisher:
    def __init__(self):
        rospy.init_node('map_tf_publisher')

        # TF 发布器
        self.br = tf2_ros.TransformBroadcaster()

        # 存储最新里程计
        self.latest_odom = None
        self.odom_received = False

        # 订阅里程计
        self.odom_sub = rospy.Subscriber('/magv/odometry/gt', Odometry, self.odom_callback)

        # 发布频率
        self.rate = rospy.Rate(50)

        self.spin()

    def odom_callback(self, msg: Odometry):
        self.latest_odom = msg
        self.odom_received = True
        self.publish_map_to_base_link_tf(msg)

    def publish_map_to_base_link_tf(self, odom_msg: Odometry):
        t = TransformStamped()

        t.header.stamp = rospy.Time.now()
        t.header.frame_id = "odom"               # map 作为父坐标系
        t.child_frame_id = "magv/base_link"     # base_link 作为子坐标系

        # 从里程计复制位姿
        t.transform.translation.x = odom_msg.pose.pose.position.x
        t.transform.translation.y = odom_msg.pose.pose.position.y
        t.transform.translation.z = odom_msg.pose.pose.position.z
        t.transform.rotation = odom_msg.pose.pose.orientation

        # 发布 TF
        self.br.sendTransform(t)

    def spin(self):
        while not rospy.is_shutdown():
            if self.odom_received:
                # 保证持续发布 TF，即使 odom 没有新消息
                self.publish_map_to_base_link_tf(self.latest_odom)
            self.rate.sleep()


if __name__ == '__main__':
    try:
        MapTfPublisher()
    except rospy.ROSInterruptException:
        pass
