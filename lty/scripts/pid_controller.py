# pid_controller.py
import math
import numpy as np
import tf.transformations as tft
from geometry_msgs.msg import Twist
import tf

class PIDController:
    def __init__(self, dt=0.1):
        self.angle_pid = PIDController.Simple(kp=1.5, ki=0.0, kd=0.1, dt=dt)
        self.speed_pid = PIDController.Simple(kp=2.0, ki=0.0, kd=0.15, dt=dt)

    class Simple:
        def __init__(self, kp, ki, kd, dt):
            self.kp = kp
            self.ki = ki
            self.kd = kd
            self.dt = dt
            self.integral = 0
            self.prev_error = 0
            self.world_path = None

        def control(self, error):
            self.integral += error * self.dt
            derivative = (error - self.prev_error) / self.dt
            self.prev_error = error
            return self.kp * error + self.kd * derivative

    def get_yaw(self, pose):
        quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        return tft.euler_from_quaternion(quat)[2]

    def angle_diff(self, a, b):
        d = a - b
        while d > math.pi:
            d -= 2 * math.pi
        while d < -math.pi:
            d += 2 * math.pi
        return d

    def compute_rotation_only(self, current_pose, target_pose):
        # 从目标姿态的四元数中获取目标 yaw 角
        target_quat = (
            target_pose.orientation.x,
            target_pose.orientation.y,
            target_pose.orientation.z,
            target_pose.orientation.w
        )
        _, _, target_yaw = tf.transformations.euler_from_quaternion(target_quat)
        
        # 获取当前姿态的 yaw 角
        current_yaw = self.get_yaw(current_pose)
        
        # 计算角度误差（考虑角度周期性）
        yaw_error = self.angle_diff(target_yaw, current_yaw)
        
        # 创建控制命令
        cmd = Twist()
        cmd.angular.z = self.angle_pid.control(yaw_error)  # 角速度控制
        cmd.linear.x = 0.0  # 线速度为零，仅旋转
        return cmd
    
    def init_path_world(self, path):
        if path is None or len(path) < 2:
            return None

        self.world_path = path
        
    def compute_path_control_world(self, current_pose, path, lookahead=0.5, stop_threshold=0.2, start_angle_threshold=math.radians(5)):
        import math
        from geometry_msgs.msg import Twist

        # 当前姿态
        cx, cy = current_pose.position.x, current_pose.position.y
        current_yaw = self.get_yaw(current_pose)

        # 找到离当前位置最近的路径点
        closest_index = 0
        min_dist = float('inf')
        for i, (px, py) in enumerate(self.world_path):
            dist = math.hypot(px - cx, py - cy)
            if dist < min_dist:
                min_dist = dist
                closest_index = i

        # 找前瞻点
        target_point = self.world_path[-1]
        for i in range(closest_index, len(self.world_path)):
            px, py = self.world_path[i]
            dist = math.hypot(px - cx, py - cy)
            if dist >= lookahead:
                target_point = (px, py)
                break

        # 前馈计算
        dx = target_point[0] - cx
        dy = target_point[1] - cy
        angle_to_target = math.atan2(dy, dx)
        heading_error = self.angle_diff(angle_to_target, current_yaw)

        k_ff = 2.0
        ff_angular = k_ff * heading_error
        base_speed = 0.5
        ff_linear = base_speed * (1.0 - min(abs(heading_error) / math.radians(90), 1.0))

        # 反馈计算
        distance_error = math.hypot(dx, dy)
        fb_linear = self.speed_pid.control(distance_error)
        fb_angular = self.angle_pid.control(heading_error)

        cmd = Twist()

        # -------- 起点旋转优先逻辑 --------
        if closest_index == 0 and abs(heading_error) > start_angle_threshold:
            # 仅旋转到合适角度，不前进
            cmd.linear.x = 0.0
            cmd.angular.z = fb_angular
            return cmd

        # -------- 终点防超调逻辑 --------
        if distance_error < stop_threshold:
            cmd.linear.x = max(min(fb_linear, 0.3), 0.0)
            cmd.angular.z = fb_angular
        else:
            cmd.linear.x = ff_linear + fb_linear
            cmd.angular.z = ff_angular + fb_angular

        # 限制输出范围
        cmd.linear.x = max(min(cmd.linear.x, 0.5), 0.0)
        cmd.angular.z = max(min(cmd.angular.z, 1.0), -1.0)

        return cmd
