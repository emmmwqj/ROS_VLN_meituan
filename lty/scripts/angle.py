#!/usr/bin/env python3
import rospy
import tf
import math
from enum import Enum
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import String

class NavigatorState(Enum):
    IDLE = "idle"
    TURNING = "turning"

class AngleController:
    def __init__(self):
        rospy.init_node("angle_controller_node")
        self.rate = rospy.Rate(20)

        self.state = NavigatorState.IDLE
        self.current_pose = None
        self.target_pose = None
        # 发布器
        self.cmd_pub = rospy.Publisher('/angle_controller/cmd_vel', Twist, queue_size=1)
        self.status_pub = rospy.Publisher('/navigation/status', String, queue_size=1)

        # 订阅器
        rospy.Subscriber('/magv/odometry/gt', Odometry, self.odom_callback)
        rospy.Subscriber('/move_base_simple/turn', PoseStamped, self.turn_callback)

    def odom_callback(self, msg):
        self.current_pose = msg.pose.pose

    def turn_callback(self, msg):
        if self.current_pose is None:
            rospy.logwarn("未收到里程计，忽略转向指令")
            return
        self.target_pose = msg.pose
        self.state = NavigatorState.TURNING
        rospy.loginfo("收到转向指令，进入 TURNING 状态")

    def check_rotation_completed(self, threshold_radians=math.radians(5)):
        """ 判断是否已转到目标角度 """
        if not self.current_pose or not self.target_pose:
            return False
        current_quat = (
            self.current_pose.orientation.x,
            self.current_pose.orientation.y,
            self.current_pose.orientation.z,
            self.current_pose.orientation.w
        )
        _, _, current_yaw = tf.transformations.euler_from_quaternion(current_quat)
        target_quat = (
            self.target_pose.orientation.x,
            self.target_pose.orientation.y,
            self.target_pose.orientation.z,
            self.target_pose.orientation.w
        )
        _, _, target_yaw = tf.transformations.euler_from_quaternion(target_quat)

        yaw_error = target_yaw - current_yaw
        yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi
        return abs(yaw_error) < threshold_radians

    def handle_turning(self):
        """ 闭环控制角度 """
        if not (self.current_pose and self.target_pose):
            return

        current_quat = (
            self.current_pose.orientation.x,
            self.current_pose.orientation.y,
            self.current_pose.orientation.z,
            self.current_pose.orientation.w
        )
        _, _, current_yaw = tf.transformations.euler_from_quaternion(current_quat)
        target_quat = (
            self.target_pose.orientation.x,
            self.target_pose.orientation.y,
            self.target_pose.orientation.z,
            self.target_pose.orientation.w
        )
        _, _, target_yaw = tf.transformations.euler_from_quaternion(target_quat)

        yaw_error = target_yaw - current_yaw
        yaw_error = (yaw_error + math.pi) % (2 * math.pi) - math.pi

        cmd = Twist()
        cmd.angular.z = 0.8 * yaw_error   # 比例控制
        self.cmd_pub.publish(cmd)

        if self.check_rotation_completed():
            rospy.loginfo("转向完成，回到 IDLE")
            self.target_pose = None
            self.state = NavigatorState.IDLE
            self.cmd_pub.publish(Twist())  # 停止转动

    def run(self):
        while not rospy.is_shutdown():
            if self.state == NavigatorState.TURNING:
                self.handle_turning()
            self.status_pub.publish(self.state.value)
            self.rate.sleep()

if __name__ == '__main__':
    try:
        ctrl = AngleController()
        ctrl.run()
    except rospy.ROSInterruptException:
        pass
