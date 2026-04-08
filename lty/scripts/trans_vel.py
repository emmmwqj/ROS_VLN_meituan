#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist

class CmdVelRelay:
    def __init__(self):
        rospy.init_node("cmd_vel_relay", anonymous=True)

        # 发布者：转发到 /cmd_vel
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)

        # 订阅者：监听 /magv/omni_drive_controller/cmd_vel
        self.cmd_sub = rospy.Subscriber(
            "/magv/omni_drive_controller/cmd_vel",
            Twist,
            self.cmd_callback
        )

        rospy.loginfo("CmdVelRelay node started: relaying /magv/omni_drive_controller/cmd_vel -> /cmd_vel")

    def cmd_callback(self, msg):
        # 原样转发消息
        self.cmd_pub.publish(msg)

if __name__ == "__main__":
    try:
        relay = CmdVelRelay()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
