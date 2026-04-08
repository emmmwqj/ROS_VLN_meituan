#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
import math
from enum import Enum
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Int32

class DecisionState(Enum):
    IDLE = "idle"
    NAVIGATING = "navigating"
    COMPLETED = "completed"

class PredefinedRouteNode:
    def __init__(self):
        rospy.init_node("predefined_route_node")
        self.rate = rospy.Rate(5)

        # 状态与任务
        self.current_state = DecisionState.IDLE
        self.task_queue = []  # 存储目标点 (x, y)
        self.current_target = None

        # 当前机器人位姿
        self.robot_pos = [0.0, 0.0]

        # 发布器
        self.goal_pub = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=10)
        self.stop_pub = rospy.Publisher("/status", Int32, queue_size=1)

        # 订阅器
        rospy.Subscriber("/magv/odometry/gt", Odometry, self.odom_callback)

        rospy.loginfo("Predefined route node initialized.")

    def odom_callback(self, msg):
        self.robot_pos[0] = msg.pose.pose.position.x
        self.robot_pos[1] = msg.pose.pose.position.y

    def publish_goal(self, x, y):
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = rospy.Time.now()
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.orientation.w = 1.0  # 朝向保持默认
        self.goal_pub.publish(goal)
        rospy.loginfo(f"[NAVIGATING] 发布目标点: ({x:.2f}, {y:.2f})")

    def check_arrival(self, threshold=0.45):
        if self.current_target is None:
            return False
        dx = self.robot_pos[0] - self.current_target[0]
        dy = self.robot_pos[1] - self.current_target[1]
        distance = math.hypot(dx, dy)
        rospy.loginfo(f"[NAVIGATING] 当前距离目标: {distance:.2f} m")
        return distance <= threshold

    def state_machine_update(self):
        if self.current_state == DecisionState.IDLE:
            if self.task_queue:
                self.current_target = self.task_queue.pop(0)
                self.publish_goal(*self.current_target)
                self.current_state = DecisionState.NAVIGATING
            else:
                rospy.loginfo("[IDLE] 无任务，等待中...")

        elif self.current_state == DecisionState.NAVIGATING:
            if self.check_arrival():
                rospy.loginfo(f"[NAVIGATING] 到达目标点: {self.current_target}")
                if self.task_queue:
                    self.current_target = self.task_queue.pop(0)
                    self.publish_goal(*self.current_target)
                else:
                    rospy.loginfo("[NAVIGATING] 所有目标点完成 ✅")
                    self.stop_pub.publish(0)
                    self.current_state = DecisionState.COMPLETED

        elif self.current_state == DecisionState.COMPLETED:
            rospy.loginfo("[COMPLETED] 路径执行完毕，节点退出")
            rospy.signal_shutdown("任务完成")

    def run(self):
        while not rospy.is_shutdown():
            self.state_machine_update()
            self.rate.sleep()


if __name__ == "__main__":
    try:
        node = PredefinedRouteNode()
        # 预设路线示例：[(x1, y1), (x2, y2), (x3, y3)]
        node.task_queue = [(5.5, 5.5)]
        rospy.sleep(10.0)
        node.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("Node shutdown")
