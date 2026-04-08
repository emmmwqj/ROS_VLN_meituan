#!/usr/bin/env python3
import rospy
import tf
import math
import numpy as np
from enum import Enum
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from std_msgs.msg import String
from sensor_msgs.msg import LaserScan

class NavigatorState(Enum):
    IDLE = "idle"
    TURNING = "turn"
    NAVIGATING = "navigating"

class Navigator:
    def __init__(self):
        rospy.init_node("navigator_node")
        self.rate = rospy.Rate(20)

        self.state = NavigatorState.IDLE
        self.current_pose = None
        self.target_pose = None
        self.last_update_pose = None

        # 探索参数
        self.explore_dir = None
        self.explore_origin = None
        self.explore_total_distance = 5.0
        self.explore_step_distance = 2.0
        self.cold_cnt = 0

        # 中止探索标志
        self.abort_explore = True

        # costmap
        self.global_costmap = None
        self.costmap_info = None

        # 发布器
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.status_pub = rospy.Publisher('/navigation/status', String, queue_size=1)
        self.goal_pub = rospy.Publisher('/move_base_simple/goal', PoseStamped, queue_size=1)

        # 订阅器
        rospy.Subscriber('/magv/odometry/gt', Odometry, self.odom_callback)
        rospy.Subscriber('/scan', LaserScan, self.scan_callback)
        rospy.Subscriber('/move_base_simple/turn', PoseStamped, self.turn_callback)
        rospy.Subscriber('/explore_goal', PoseStamped, self.explore_callback)
        rospy.Subscriber('/move_base/global_costmap/costmap', OccupancyGrid, self.costmap_callback)
        rospy.Subscriber('/explore_abort', String, self.abort_callback)
        self.listener = tf.TransformListener()

    def odom_callback(self, msg):
        self.current_pose = msg.pose.pose

    def scan_callback(self, msg):
        # 可以在这里更新局部地图，如果有需要
        pass

    def costmap_callback(self, msg):
        self.global_costmap = msg.data
        self.costmap_info = msg.info

    def turn_callback(self, msg):
        if self.current_pose is None:
            return
        self.target_pose = msg.pose
        self.state = NavigatorState.TURNING

    def explore_callback(self, msg):
        self.abort_explore = False

        position = msg.pose.position
        yaw = tf.transformations.euler_from_quaternion((
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w
        ))[2]
        self.explore_origin = position
        self.explore_dir = np.array([math.cos(yaw), math.sin(yaw)])
        rospy.loginfo(f"探索起点: {self.explore_origin}, 方向: {self.explore_dir}")
        self.update_explore_goal(force=True)

    def abort_callback(self, msg):
        if msg.data.lower() in ["true", "1", "stop", "abort"]:
            rospy.loginfo("收到中止探索指令")
            self.abort_explore = True
            self.state = NavigatorState.IDLE
            self.explore_dir = None
            self.explore_origin = None
            self.target_pose = None


    def distance(self, p1, p2):
        return math.hypot(p1.x - p2[0], p1.y - p2[1])

    def should_update_explore_goal(self):
        if self.abort_explore:  # 中止探索后不再生成目标
            return
        self.cold_cnt += 1
        if self.cold_cnt < 25:
            return False
        if self.last_update_pose is None:
            return True
        dist = self.distance(self.current_pose.position, 
                             (self.last_update_pose.x, self.last_update_pose.y))
        return dist >= self.explore_step_distance

    def world_to_costmap_index(self, x, y):
        """
        将世界坐标 (x, y) 转为 costmap 数据索引
        """
        if self.costmap_info is None:
            return None
        origin_x = self.costmap_info.origin.position.x
        origin_y = self.costmap_info.origin.position.y
        resolution = self.costmap_info.resolution
        mx = int((x - origin_x) / resolution)
        my = int((y - origin_y) / resolution)
        if 0 <= mx < self.costmap_info.width and 0 <= my < self.costmap_info.height:
            return my * self.costmap_info.width + mx
        else:
            return None

    def is_occupied(self, x, y):
        """
        检测目标点是否在全局障碍物上
        """
        if self.global_costmap is None or self.costmap_info is None:
            return False
        idx = self.world_to_costmap_index(x, y)
        if idx is None:
            return True  # 地图外视为障碍
        # 0 free, 100 occupied, -1 unknown
        return self.global_costmap[idx] > 50

    def update_explore_goal(self, force=False):
        if self.current_pose is None or self.explore_origin is None or self.explore_dir is None:
            return

        if not force and not self.should_update_explore_goal():
            return

        px, py = self.current_pose.position.x, self.current_pose.position.y
        ox, oy = self.explore_origin.x, self.explore_origin.y
        dx, dy = self.explore_dir

        t = ((px - ox) * dx + (py - oy) * dy)
        proj_x = ox + t * dx
        proj_y = oy + t * dy

        candidate_x = proj_x + dx * self.explore_total_distance
        candidate_y = proj_y + dy * self.explore_total_distance

        if self.is_occupied(candidate_x, candidate_y):
            rospy.logwarn("探索目标点在障碍物中，跳过更新")
            return

        goal = PoseStamped()
        goal.header.frame_id = "odom"
        goal.header.stamp = rospy.Time.now()
        goal.pose.position.x = candidate_x
        goal.pose.position.y = candidate_y
        goal.pose.orientation.w = 1.0
        self.goal_pub.publish(goal)
        self.last_update_pose = self.current_pose.position
        self.state = NavigatorState.NAVIGATING
        self.cold_cnt = 0
        rospy.loginfo(f"发送新探索目标: ({candidate_x:.2f}, {candidate_y:.2f})")

    def check_rotation_completed(self, threshold_radians=math.radians(10)):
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
        if self.current_pose and self.target_pose:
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
            cmd.angular.z = 0.8 * yaw_error
            self.cmd_pub.publish(cmd)

        if self.check_rotation_completed():
            rospy.loginfo("转角完成")
            self.target_pose = None
            self.state = NavigatorState.IDLE
            self.cmd_pub.publish(Twist())

    def run(self):
        while not rospy.is_shutdown():
            if self.state == NavigatorState.TURNING:
                self.handle_turning()
            elif self.state == NavigatorState.NAVIGATING:
                if self.explore_dir is not None:
                    self.update_explore_goal()

            self.status_pub.publish(self.state.value)
            self.rate.sleep()


if __name__ == '__main__':
    try:
        nav = Navigator()
        nav.run()
    except rospy.ROSInterruptException:
        pass
