#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import PointCloud, PointCloud2, PointField
from sensor_msgs import point_cloud2
from geometry_msgs.msg import Point32
import std_msgs.msg

class CloudConverter:
    def __init__(self):
        rospy.init_node('cloud_converter', anonymous=True)
        self.sub = rospy.Subscriber('/magv/scan/d', PointCloud, self.callback)
        self.pub = rospy.Publisher('/magv/scan/3d', PointCloud2, queue_size=10)

    def callback(self, msg):
        header = std_msgs.msg.Header()
        header.stamp = msg.header.stamp
        header.frame_id = msg.header.frame_id

        points = [(p.x, p.y, p.z) for p in msg.points]

        pc2_msg = point_cloud2.create_cloud_xyz32(header, points)
        self.pub.publish(pc2_msg)

if __name__ == '__main__':
    CloudConverter()
    rospy.spin()
