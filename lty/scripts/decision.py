#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
import math
import numpy as np
import json
from enum import Enum
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import Odometry, OccupancyGrid
from std_msgs.msg import String, Bool
from visualization_msgs.msg import Marker, MarkerArray
from actionlib_msgs.msg import GoalStatusArray
import tf2_ros
import tf
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Int32
import time
from parse_goal_direction import parse_goal_direction
from parse_goal_direction import validate_direction
from std_srvs.srv import SetBool, SetBoolResponse
import os
import time
import rospkg
import yaml
from actionlib_msgs.msg import GoalID

class DecisionState(Enum):
    IDLE = "idle"
    PROCESSING = "processing"
    EXPLORING = "exploring"
    SCAN = "scan"
    APPROACHING = "approaching"
    COMPLETED = "completed"
    ERROR = "error"
    MARK = 'mark'
    EXP_MARK = "explore_marker"
    
class NavigatorState(Enum):
    IDLE = "idle"
    TURNING = "turning"

# 获取当前功能包路径
rospack = rospkg.RosPack()
package_path = rospack.get_path('lty')  # 替换为实际功能包名

# 拼接config文件夹下的YAML文件路径
yaml_path = package_path + '/config/main_config.yaml'  # 替换为实际文件名

# 读取YAML文件
with open(yaml_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

class DecisionMaker:
    def __init__(self):
        rospy.init_node("decision_maker_node", anonymous=False)
        self.rate = rospy.Rate(10)

        # -------------------- 状态管理 --------------------
        self.current_state = DecisionState.IDLE
        self.task_queue = []
        self.current_task = None
        self.exploration_stage = None  # {"stage": int, "direction": str, "start_pos": np.array}
        self.better_now = False
        self.instruction_state = False
        self.marker_update = False
        # -------------------- 机器人状态 --------------------
        self.robot_pos = np.array([0.0, 0.0, 0.0])
        self.robot_yaw = 0.0
        self.nav_status = None
        self.if_init = False
        
        self.last_scan_pos = None
        self.scan_interval = 12.0   # 每走 2m 进入一次扫描
        self.scan_angles = [math.radians(62), math.radians(-62), 0]
        self.scan_step = 0
        
        self.state = NavigatorState.IDLE
        
        self.no_update_count = 0
        
        self.global_costmap = None
        self.local_costmap = None

        # -------------------- 目标管理 --------------------
        # self.detected_targets = []  # [{"class": str, "conf": float, "x": float, "y": float, "stage": int}]
        self.current_target = None
        self.clustered_markers = []
        self.end_x = 0
        self.end_y = 0
        self.detected_targets = []  # 每个元素是一个 dict，表示一个稳定追踪中的目标
        self.last_target_pos = None



        # -------------------- 发布器 --------------------
        self.goal_pub = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=10)
        self.debug_pub = rospy.Publisher("/decision/debug", String, queue_size=10)
        self.marker_pub = rospy.Publisher("/candidate_markers", MarkerArray, queue_size=1)
        self.stop_pub = rospy.Publisher("/status", Int32, queue_size=1)
        self.instruction = rospy.Publisher("/instruction_state", Bool, queue_size=1)
        self.turn_pub = rospy.Publisher('/move_base_simple/turn', PoseStamped, queue_size=1)

        self.cancel_pub = rospy.Publisher('/move_base/cancel', GoalID, queue_size=1, latch=True)
        # -------------------- 订阅器 --------------------
        rospy.Subscriber("/magv/odometry/gt", Odometry, self.odom_callback)
        rospy.Subscriber("/detected_positions", String, self.detected_objects_callback)

        rospy.Subscriber("/move_base/status", GoalStatusArray, self.nav_status_callback)
        rospy.Subscriber("/aruco/birdseye/detections", String, self.detected_marker_callback)
        rospy.Subscriber('/instruction', String, self.instruction_callback)
        rospy.Subscriber('/navigation/status', String, self.status_callback)
        
        rospy.Subscriber("/move_base/global_costmap/costmap", OccupancyGrid, self.global_costmap_callback)
        rospy.Subscriber("/move_base/local_costmap/costmap", OccupancyGrid, self.local_costmap_callback)

        # -------------------- 地图信息 --------------------
        self.costmap = None

        rospy.loginfo("Decision maker node initialized.")

    # -------------------- 回调 --------------------
    
    def status_callback(self, msg: String):
        if msg.data == NavigatorState.IDLE.value:
            self.state = NavigatorState.IDLE
        elif msg.data == NavigatorState.TURNING.value:
            self.state = NavigatorState.TURNING
            
    def odom_callback(self, msg):
        self.if_init = True
        self.robot_pos = np.array([msg.pose.pose.position.x,
                                   msg.pose.pose.position.y,
                                   msg.pose.pose.position.z])
        self.robot_yaw = self.get_yaw_from_quaternion(msg.pose.pose.orientation)
        
    def nav_status_callback(self, msg: GoalStatusArray):
        if not msg.status_list:
            self.nav_status = None
            return

        # 取最后一个状态作为当前状态
        latest_status = msg.status_list[-1]
        self.nav_status = latest_status.status

    def detected_objects_callback(self, msg):
        try:
            objects = json.loads(msg.data)
            now = rospy.Time.now().to_sec()

            for obj in objects:
                obj_class = obj["class"]
                obj_pos = np.array([obj["x"], obj["y"]])
                obj_conf = obj["conf"]

                vector_1 = np.array([obj["x"], obj["y"]]) - self.exploration_stage["start_pos"]
                vector_2 = self.get_direction_vector(self.exploration_stage["direction"])
                if np.dot(vector_1, vector_2) > 0:

                    # 找到同类目标里是否有聚类半径内的
                    match_found = False
                    for t in self.detected_targets:
                        if t["class"] == obj_class:
                            dist = np.linalg.norm(obj_pos - np.array([t["x"], t["y"]]))
                            if dist < 1.5:  # 聚类半径，可调参数
                                match_found = True
                                t["count"] += 1
                                t["last_update"] = now
                                # 更新位置与置信度（置信度更高才更新位置）
                                if obj_conf >= t["conf"]:
                                    t["x"], t["y"], t["conf"] = obj_pos[0], obj_pos[1], obj_conf
                                    self.better_now = True
                                break

                    # 如果没有匹配到已有目标，则新建
                    if not match_found:
                        self.detected_targets.append({
                            "class": obj_class,
                            "x": obj_pos[0],
                            "y": obj_pos[1],
                            "conf": obj_conf,
                            "count": 1,
                            "last_update": now
                        })

        except Exception as e:
            rospy.logwarn("Failed to parse detected objects JSON: {}".format(e))


    def get_stable_target(self, target_class, min_count=config["min_count"], max_age=config["max_age"]):
        """
        获取稳定的目标：类别相同，检测次数大于 min_count，
        且最近 max_age 秒内更新过。
        如果有多个，返回距离机器人最近的一个。
        """
        now = rospy.Time.now().to_sec()
        candidates = []

        rospy.loginfo(f"[StableTargets] Filtering: class={target_class}, min_count={min_count}, max_age={max_age:.1f}")

        for t in self.detected_targets:
            age = now - t["last_update"]
            dist = np.linalg.norm(np.array([t["x"], t["y"]]) - self.robot_pos[:2]) if hasattr(self, "robot_pos") else float("inf")

            rospy.loginfo(
                f"[StableTargets] Candidate -> class={t['class']}, count={t['count']}, "
                f"conf={t['conf']:.2f}, age={age:.2f}s, dist={dist:.2f}, pos=({t['x']:.2f},{t['y']:.2f})"
            )

            if t["class"] != target_class:
                rospy.loginfo("  ✗ Rejected (class mismatch)")
                continue
            if t["count"] < min_count:
                rospy.loginfo(f"  ✗ Rejected (count {t['count']} < {min_count})")
                continue
            if age > max_age:
                rospy.loginfo(f"  ✗ Rejected (too old, {age:.2f}s > {max_age:.2f}s)")
                continue

            rospy.loginfo("  ✓ Accepted as candidate")
            candidates.append((dist, t))

        if not candidates:
            rospy.loginfo("[StableTargets] No stable targets found")
            return None

        # 选取距离最近的
        candidates.sort(key=lambda x: x[0])
        nearest = candidates[0][1]
        rospy.loginfo(f"[StableTargets] Selected nearest target: class={nearest['class']} "
                    f"pos=({nearest['x']:.2f},{nearest['y']:.2f}), dist={candidates[0][0]:.2f}")
        return nearest


    def detected_marker_callback(self, msg):
        try:
            objects = json.loads(msg.data)
            if not objects:
                return

            robot_pos_xy = np.array(self.robot_pos[:2], dtype=np.float32)

            for obj in objects:
                world_xy = np.array(obj.get("world", [0, 0]), dtype=np.float32)
                dist_to_robot = np.linalg.norm(world_xy - robot_pos_xy)

                # 过滤掉离机器人太近的 (<2m)，防止误检
                if dist_to_robot < config["marker_distance"]:
                    continue

                matched = False
                for i, marker in enumerate(self.clustered_markers):
                    old_xy = np.array(marker["world"], dtype=np.float32)
                    if np.linalg.norm(world_xy - old_xy) < config["same_marker"]:  # 1m 内认为同类
                        matched = True
                        # 如果新检测更可靠，替换掉旧的
                        self.clustered_markers[i]["count"] += 1
                    if obj["conf"] > marker["conf"]:
                        self.clustered_markers[i]["world"] = obj["world"]
                        self.clustered_markers[i]["conf"] = obj["conf"]
                        self.marker_update = True
                    # break


                if not matched:
                    # 新的 marker，加入列表
                    obj["count"] = 1
                    self.clustered_markers.append(obj)

            # 调试输出（只显示 count >= 2 的）
            stable_markers = [m for m in self.clustered_markers if m["count"] >= 2]
            rospy.loginfo(f"Stable clustered markers: {len(stable_markers)}")
            for m in stable_markers:
                rospy.loginfo(f" -> marker x:{m['world'][0]:.2f} y:{m['world'][1]:.2f} conf:{m['conf']:.2f} count:{m['count']}")

        except Exception as e:
            rospy.logwarn(f"Failed to parse detection JSON: {e}")

    def get_nearest_marker(self, min_count: int = config["min_count_marker"]):
        """
        从聚类后的 markers 中找到距离机器人最近的一个
        只返回出现次数 >= min_count 的稳定 marker
        同时打印所有 markers 的调试信息（包括距离）
        """
        if not hasattr(self, "clustered_markers") or not self.clustered_markers:
            rospy.loginfo("No clustered markers available.")
            return None

        robot_pos_xy = np.array(self.robot_pos[:2], dtype=np.float32)
        nearest_marker = None
        min_dist = float("inf")

        for i, marker in enumerate(self.clustered_markers):
            world_xy = np.array(marker.get("world", [0, 0]), dtype=np.float32)
            dist = np.linalg.norm(world_xy - robot_pos_xy)
            count = marker.get("count", 0)
            conf = marker.get("conf", 0.0)

            # 调试打印每一个 marker
            rospy.loginfo(
                f"[Marker {i}] x:{world_xy[0]:.2f}, y:{world_xy[1]:.2f}, "
                f"dist:{dist:.2f}, conf:{conf:.2f}, count:{count}, "
                f"stable:{count >= min_count}"
            )

            # 只考虑稳定的 marker
            if count < min_count:
                continue

            if dist < min_dist:
                min_dist = dist
                nearest_marker = marker

        if nearest_marker is not None:
            rospy.loginfo(
                f"Nearest stable marker -> "
                f"x:{nearest_marker['world'][0]:.2f}, "
                f"y:{nearest_marker['world'][1]:.2f}, "
                f"dist:{min_dist:.2f}, "
                f"conf:{nearest_marker['conf']:.2f}, "
                f"count:{nearest_marker['count']}"
            )
        else:
            rospy.loginfo("No stable markers found.")

        return nearest_marker


    def global_costmap_callback(self, msg):
        """全局costmap回调函数，更新全局地图数据"""
        self.global_costmap = msg
        # 可选：添加调试信息
        # rospy.logdebug("Updated global costmap (width: %d, height: %d)", 
        #               msg.info.width, msg.info.height)

    def local_costmap_callback(self, msg):
        """局部costmap回调函数，更新局部地图数据"""
        self.local_costmap = msg
        # 可选：添加调试信息
        # rospy.logdebug("Updated local costmap (width: %d, height: %d)", 
        #               msg.info.width, msg.info.height)


    def instruction_callback(self, msg):
        rospy.loginfo(f"收到指令: {msg.data}") 

        start_time = time.time()   # 记录推理开始时间
        command_counts = {}        # 用于统计各有效指令的出现次数
        max_attempts = config["max_attempts"]           # 最大尝试次数

        for i in range(max_attempts):
            # 解析整条指令（保留原函数名）
            full_command = parse_goal_direction(msg.data)
            # 验证整条指令是否有效（保留原函数名）
            if validate_direction(full_command):
                # 统计有效指令的出现次数
                if full_command in command_counts:
                    command_counts[full_command] += 1
                else:
                    command_counts[full_command] = 1
                rospy.loginfo(f"第{i+1}次解析成功: {full_command}")
            else:
                rospy.logwarn(f"第{i+1}次解析无效: {full_command}")

        # 确定出现次数最多的有效指令
        if command_counts:
            # 按出现次数排序，取最多的那个指令
            most_frequent_cmd = max(command_counts.items(), key=lambda x: x[1])[0]
            processed_command = self.format_and_pair_merge(most_frequent_cmd)
            rospy.loginfo(f"最终选择的指令 ({command_counts[most_frequent_cmd]}次出现): {processed_command}")
            
            node.task_queue = node.parse_command(processed_command)
            self.instruction_state = True
            
            elapsed_time = time.time() - start_time
            rospy.loginfo(f"推理完成，用时 {elapsed_time:.3f} 秒")
        else:
            # 所有尝试都无效的情况
            rospy.logwarn(f"{max_attempts}次尝试均失败，指令解析失败")
            self.stop_pub.publish(0)
            
            elapsed_time = time.time() - start_time
            rospy.loginfo(f"指令解析失败，总耗时 {elapsed_time:.3f} 秒")


    # -------------------- 工具函数 --------------------
    def get_yaw_from_quaternion(self, quat):
        from tf.transformations import euler_from_quaternion
        q = [quat.x, quat.y, quat.z, quat.w]
        _, _, yaw = euler_from_quaternion(q)
        return yaw

    def distance(self, pos1, pos2):
        return math.hypot(pos1[0] - pos2[0], pos1[1] - pos2[1])
    
    def format_and_pair_merge(self, input_str):
        # 定义需要简化的短语映射
        simplifications = {
            "tractor trailer": "tractor",
            "fire hydrant": "fire",
            "traffic cone": "cone"
        }
        
        # 去除引号并分割成列表
        items = [item.strip('" ') for item in input_str.split(',')]
        
        # 处理每个元素，应用简化规则
        processed = []
        for item in items:
            # 检查是否需要简化
            for original, simplified in simplifications.items():
                if item == original:
                    item = simplified
                    break
            processed.append(item)
        
        # 计算需要处理的元素数量（确保是偶数）
        num_items = len(processed)
        if num_items % 2 != 0:
            # 如果是奇数，去除最后一个元素
            processed = processed[:-1]
        
        # 两两合并元素
        merged = []
        for i in range(0, len(processed), 2):
            merged.append(f"{processed[i]} {processed[i+1]}")
        
        # 用逗号连接合并后的结果
        return ','.join(merged)

    # -------------------- 指令解析 --------------------
    def parse_command(self, command):
        tasks = []
        parts = command.lower().split(",")
        for p in parts:
            words = p.strip().split()
            if len(words) == 2:
                direction, obj = words
                tasks.append({"direction": direction, "object": obj})
        return tasks

    # -------------------- 发布导航 --------------------
    def publish_goal(self, x, y):
        msg = PoseStamped()
        msg.header.frame_id = "odom"
        msg.header.stamp = rospy.Time.now()
        msg.pose.position.x = x
        msg.pose.position.y = y

        # ====== 新增：根据探索起点和方向向量设置朝向 ======
        dir_vec = self.get_direction_vector(self.exploration_stage["direction"])
        yaw = math.atan2(dir_vec[1], dir_vec[0])   # 方向向量 -> 朝向角
        q = tf.transformations.quaternion_from_euler(0, 0, yaw)

        msg.pose.orientation.x = q[0]
        msg.pose.orientation.y = q[1]
        msg.pose.orientation.z = q[2]
        msg.pose.orientation.w = q[3]
        # ===========================================

        self.goal_pub.publish(msg)
        rospy.loginfo(f"Navigating to ({x:.2f}, {y:.2f}), yaw={yaw:.2f} rad")

    # -------------------- 探索候选点生成 --------------------
    def select_exploration_point(self, init_step = config["init_step"], step_size=config["step_size"], forward_samples=config["forward_samples"],
                                lateral_range=config["lateral_range"], lateral_samples=config["lateral_samples"]):
        """
        基于探索起点和方向，动态生成探索候选点：
        - 将机器人投影到探索射线上
        - 在射线上采样多个纵向基准点 (forward_samples)
        - 在每个基准点上进行横向采样 (lateral_samples)
        - 使用 costmap 判断是否自由
        - 对候选点评分: 距离机器人近 & 垂直距离到探索射线近
        """
        O = np.array(self.exploration_stage["start_pos"])
        dir_vec = np.array(self.get_direction_vector(self.exploration_stage["direction"]))
        dir_vec = dir_vec / (np.linalg.norm(dir_vec) + 1e-6)  # 归一化
        robot_pos = np.array(self.robot_pos[:2])

        # 1. 机器人投影到射线上
        proj_len = np.dot(robot_pos - O, dir_vec)
        proj_point = O + proj_len * dir_vec

        candidates = []
        markers = MarkerArray()
        lateral_vec = np.array([-dir_vec[1], dir_vec[0]])  # 横向单位向量
        marker_id = 0

        # 2. 纵向采样：沿射线前推多个点
        for f in range(forward_samples):
            forward = proj_point + f * step_size * dir_vec + init_step * dir_vec

            # 3. 横向采样：以 forward 为中心横向偏移
            for i in np.linspace(-lateral_range, lateral_range, lateral_samples):
                candidate_pos = forward + lateral_vec * i
                x, y = candidate_pos[0], candidate_pos[1]

                if self.is_free(x, y):
                    # 评分计算
                    # 1) 距离机器人近优先
                    dist_to_robot = np.linalg.norm(robot_pos - candidate_pos)
                    # 2) 垂线距离到探索射线近优先
                    vec_to_candidate = candidate_pos - O
                    proj_len_on_line = np.dot(vec_to_candidate, dir_vec)
                    proj_point_on_line = O + proj_len_on_line * dir_vec
                    dist_to_line = np.linalg.norm(candidate_pos - proj_point_on_line)
                    # 综合评分 (可调整权重)
                    candidate_score = -0.3 * dist_to_robot - 0.7 * dist_to_line

                    candidate = {
                        "x": x,
                        "y": y,
                        "score": candidate_score
                    }
                    candidates.append(candidate)

                    # -------- Marker 可视化 --------
                    marker = Marker()
                    marker.header.frame_id = "odom"
                    marker.header.stamp = rospy.Time.now()
                    marker.ns = "candidates"
                    marker.id = marker_id
                    marker_id += 1
                    marker.type = Marker.SPHERE
                    marker.action = Marker.ADD
                    marker.pose.position.x = x
                    marker.pose.position.y = y
                    marker.pose.position.z = 0.1
                    marker.pose.orientation.w = 1.0
                    marker.scale.x = 0.2
                    marker.scale.y = 0.2
                    marker.scale.z = 0.2
                    marker.color.a = 1.0
                    marker.color.r = 0.0
                    marker.color.g = 0.0
                    marker.color.b = 1.0
                    markers.markers.append(marker)

        if not candidates:
            return None

        # 4. 选择最优点
        candidates.sort(key=lambda c: c["score"], reverse=True)
        best = candidates[0]

        # 更新最佳点 marker 颜色为红色
        for m in markers.markers:
            if abs(m.pose.position.x - best["x"]) < 1e-3 and abs(m.pose.position.y - best["y"]) < 1e-3:
                m.color.r, m.color.g, m.color.b = 1.0, 0.0, 0.0

        # 5. 发布 MarkerArray
        self.marker_pub.publish(markers)

        return best
    


    # -------------------- 评分与地图检测 --------------------
    def is_free(self, x, y, margin=config["margin"]):
        """
        结合全局地图和局部地图判断 (x,y) 及其附近是否可达
        规则：
        1. 同时检查全局地图和局部地图
        2. 对于局部地图外的区域，直接视为可达
        3. 只有当两个地图都判定为可行时，才返回True
        
        margin: 安全半径 (米)，用于检查目标点周围是否有障碍
        """
        # 检查全局地图是否可行
        global_free = self._check_map(x, y, margin, self.global_costmap)
        if not global_free:
            return False  # 全局地图判定不可行，直接返回
        
        # 检查局部地图是否可行
        local_free = self._check_map(x, y, margin, self.local_costmap, treat_outside_as_free=True)
        return local_free

    def _check_map(self, x, y, margin, costmap, treat_outside_as_free=False):
        """
        辅助函数：检查单个地图中目标点是否可行
        treat_outside_as_free: 是否将地图外部区域视为可行（主要用于局部地图）
        """
        if not costmap or not costmap.info:
            rospy.logwarn("Costmap not ready, assuming point is free")
            return True  # 地图未准备好时默认可行

        grid = costmap
        origin_x = grid.info.origin.position.x
        origin_y = grid.info.origin.position.y
        res = grid.info.resolution
        width = grid.info.width
        height = grid.info.height

        # 将 margin 转换为栅格单位
        margin_cells = int(margin / res)

        def is_occupied(mx, my):
            # 检查是否越界
            if mx < 0 or my < 0 or mx >= width or my >= height:
                return not treat_outside_as_free  # 越界时根据参数决定是否视为障碍
            
            # 检查是否为障碍物
            idx = my * width + mx
            return grid.data[idx] > config["obs_value"]  # 阈值：>50 视为障碍

        # 转换目标点为 grid 索引
        mx = int((x - origin_x) / res)
        my = int((y - origin_y) / res)

        # 检查目标点及周围偏移
        for dx in range(-margin_cells, margin_cells + 1):
            for dy in range(-margin_cells, margin_cells + 1):
                if is_occupied(mx + dx, my + dy):
                    return False

        return True


    def detect_target_object(self, threshold=config["target_object_threshold"]):
        """
        判断是否存在符合条件的目标对象
        使用 get_stable_target 选出符合条件的最近目标，
        并额外要求距离 < threshold。
        """
        target = self.get_stable_target(self.current_task["object"])
        if target is None:
            rospy.loginfo("[DetectTarget] No stable target found for current task")
            return False

        dist = self.distance(self.robot_pos[:2], (target["x"], target["y"]))
        rospy.loginfo(f"[DetectTarget] Found {target['class']} at "
                    f"({target['x']:.2f},{target['y']:.2f}), dist={dist:.2f}")

        if dist < threshold:
            rospy.loginfo(f"[DetectTarget] ✓ Target within threshold {threshold}")
            return True
        else:
            rospy.loginfo(f"[DetectTarget] ✗ Target too far (dist={dist:.2f} > {threshold})")
            return False

        
        
    def select_approach_point(self, radius=config["approach_radius"], max_rings=config["approach_max_rings"], points_per_ring=config["approach_points_per_ring"],
                            w_dist=config["approach_w_dist"], w_dir=config["approach_w_dir"], w_obs=config["approach_w_obs"], w_obj=config["approach_w_obj"]):
        """
        在目标附近的同心圆上选取固定采样点，考虑：
        - 距离当前位置
        - 与探索方向一致性
        - 是否在障碍物内
        - 自适应拓展半径：如果某一圈一半以上点不在障碍物中，则认为拓展完毕，并在此基础上再加三圈
        """
        if not self.current_task or "object" not in self.current_task:
            rospy.loginfo("[ApproachPoint] No current task or task missing object key")
            return None

        # -------------------- 使用 get_stable_target --------------------
        target_obj = self.get_stable_target(self.current_task["object"])
        if target_obj is None:
            rospy.loginfo(f"[ApproachPoint] No stable target found for {self.current_task['object']}")
            return None

        rospy.loginfo(f"[ApproachPoint] Using target {target_obj['class']} at ({target_obj['x']:.2f}, {target_obj['y']:.2f})")


        self.last_target_pos = [target_obj["x"], target_obj["y"]]
        
        
        O = np.array(self.exploration_stage["start_pos"])
        dir_vec = np.array(self.get_direction_vector(self.exploration_stage["direction"]))
        dir_vec = dir_vec / (np.linalg.norm(dir_vec) + 1e-6)
        robot_pos_2d = np.array(self.robot_pos[:2])

        candidates = []
        markers = MarkerArray()

        # 自适应拓展
        ring_idx = 0
        stop_expand = False
        extra_rings_added = 0  # 记录已添加的额外圈数
        need_extra_rings = config["approach_need_extra_rings"]   # 需要额外添加的圈数

        while ring_idx < max_rings:
            r = radius * (ring_idx + 1)
            theta_offset = (np.pi / points_per_ring) * (ring_idx % 2)
            theta_list = np.linspace(0 + theta_offset, 2*np.pi + theta_offset, 
                                    points_per_ring, endpoint=False)
            
            free_count = 0
            for point_idx, theta in enumerate(theta_list):
                x = target_obj["x"] + r * np.cos(theta)
                y = target_obj["y"] + r * np.sin(theta)

                in_obstacle = not self.is_free(x, y)
                if not in_obstacle:
                    free_count += 1

                dist_robot = self.distance(robot_pos_2d, (x, y))
                vec_to_point = np.array([x - O[0], y - O[1]])
                dir_score = np.dot(vec_to_point, dir_vec) / (np.linalg.norm(vec_to_point)+1e-6)

                score = (
                    -w_dist * dist_robot
                    + w_dir * dir_score
                    - w_obs * float(in_obstacle)
                )

                unique_idx = ring_idx * points_per_ring + point_idx
                candidates.append({"x": x, "y": y, "score": score, "idx": unique_idx})

                # -------- Marker 可视化 --------
                marker = Marker()
                marker.header.frame_id = "odom"
                marker.header.stamp = rospy.Time.now()
                marker.ns = "approach_candidates"
                marker.id = unique_idx
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position.x = x
                marker.pose.position.y = y
                marker.pose.position.z = 0.1
                marker.pose.orientation.w = 1.0
                marker.scale.x = 0.15 + 0.05 * (ring_idx / max_rings)
                marker.scale.y = 0.15 + 0.05 * (ring_idx / max_rings)
                marker.scale.z = 0.15 + 0.05 * (ring_idx / max_rings)
                marker.color.a = 1.0
                marker.color.r = 0.0
                marker.color.g = 0.0
                marker.color.b = 1.0
                markers.markers.append(marker)

            # 判断是否停止拓展
            if not stop_expand:
                if free_count >= points_per_ring / 2:
                    stop_expand = True  # 标记已满足拓展条件
                    rospy.loginfo(f"[ApproachPoint] 满足拓展条件，在第 {ring_idx+1} 圈后将额外增加 {need_extra_rings} 圈")
            
            # 处理额外圈数逻辑
            if stop_expand:
                extra_rings_added += 1
                # 当额外圈数达到需求时，停止循环
                if extra_rings_added > need_extra_rings:
                    break

            ring_idx += 1
            # 防止超过最大圈数限制
            if ring_idx >= max_rings:
                rospy.logwarn(f"[ApproachPoint] 已达到最大圈数 {max_rings}，无法完成额外 {need_extra_rings} 圈的添加")
                break

        if not candidates:
            return None

        # 选择最优点
        candidates.sort(key=lambda c: c["score"], reverse=True)
        best = candidates[0]

        # 更新最佳点Marker为红色
        for m in markers.markers:
            if m.id == best["idx"]:
                m.color.r, m.color.g, m.color.b = 1.0, 0.0, 0.0
                break

        # 发布 MarkerArray
        self.marker_pub.publish(markers)

        return best

    def generate_circular_exploration_points(self, center, base_radius=config["circle_base_radius"], radius_step=config["circle_radius_step"],
                                            max_rings=config["circle_max_rings"], points_per_ring=config["circle_points_per_ring"],
                                            angle_window=np.deg2rad(30),
                                            w_dist=config["circle_w_dist"], w_dir=config["circle_w_dir"], w_obs=config["circle_w_obs"]):
        """
        基于期望角度的局部环绕探索点生成：
        - center: 目标物体位置 (cx, cy)
        - base_radius: 初始半径
        - radius_step: 半径递增步长
        - max_rings: 最大圈数
        - points_per_ring: 每圈采样点数
        - angle_window: 期望角度左右采样范围
        - w_dist/w_dir/w_obs: 权重
        返回：单个最佳可通行点以及使用的半径
        """
        cx, cy = center
        robot_x, robot_y = self.robot_pos[:2]

        # 基准角度：当前位置 -> 目标物体
        base_angle = np.arctan2(cy - robot_y, cx - robot_x)
        # 期望角度 = 基准角度逆时针 60°
        expected_angle = base_angle + np.deg2rad(60)

        candidates = []
        markers = MarkerArray()
        marker_id = 0

        for ring_idx in range(max_rings):
            r = base_radius + ring_idx * radius_step
            # 在期望角度附近均匀采样
            theta_list = np.linspace(expected_angle - angle_window/2,
                                    expected_angle + angle_window/2,
                                    points_per_ring)

            for theta in theta_list:
                x = cx + r * np.cos(theta)
                y = cy + r * np.sin(theta)

                in_obstacle = not self.is_free(x, y)

                # 距离评分
                dist_score = -w_dist * np.linalg.norm([x - robot_x, y - robot_y])
                # 方向评分：与期望角度一致性
                vec_to_point = np.array([x - robot_x, y - robot_y])
                vec_to_point /= (np.linalg.norm(vec_to_point) + 1e-6)
                dir_score = w_dir * np.dot(vec_to_point, [np.cos(expected_angle), np.sin(expected_angle)])
                # 障碍惩罚
                obs_score = -w_obs * float(in_obstacle)

                total_score = dist_score + dir_score + obs_score

                candidates.append({"x": x, "y": y, "score": total_score, "r": r, "theta": theta, "id": marker_id})

                # Marker 可视化
                marker = Marker()
                marker.header.frame_id = "odom"
                marker.header.stamp = rospy.Time.now()
                marker.ns = "circular_exploration"
                marker.id = marker_id
                marker_id += 1
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position.x = x
                marker.pose.position.y = y
                marker.pose.position.z = 0.1
                marker.pose.orientation.w = 1.0
                marker.scale.x = marker.scale.y = marker.scale.z = 0.2
                marker.color.a = 1.0
                marker.color.r = 0.0
                marker.color.g = 1.0
                marker.color.b = 0.0
                markers.markers.append(marker)

        if not candidates:
            return [], base_radius

        # 选择评分最高的点
        candidates.sort(key=lambda c: c["score"], reverse=True)
        best = candidates[0]

        # 将最佳点Marker改为红色
        for m in markers.markers:
            if m.id == best["id"]:
                m.color.r, m.color.g, m.color.b = 1.0, 0.0, 0.0
                break

        self.marker_pub.publish(markers)
        self.circular_explore_radius = best["r"]

        return [{"x": best["x"], "y": best["y"]}], best["r"]



    def select_mark_point(self, base_radius=config["mark_base_radius"], num_layers=config["mark_num_layers"], radius_step=config["mark_radius_step"],
                            num_samples_per_layer=config["mark_num_samples_per_layer"], w_dist=config["mark_w_dist"], w_obs=config["mark_w_obs"]):
        """
        在latest_marker点附近选取多层固定半径的候选点，考虑：
        - 距离当前位置
        - 是否在障碍物内
        不考虑与探索方向的一致性
        
        参数:
            base_radius: 最内层圆的半径
            num_layers: 采样的同心圆层数
            radius_step: 每层半径的增量
            num_samples_per_layer: 每层的采样点数量
        """
        # 使用聚类后的最近 marker，而不是最新的 marker
        nearest_marker = self.get_nearest_marker()
        if nearest_marker is None:
            rospy.loginfo("No valid nearest marker available.")
            return None

        latest_xy = np.array(nearest_marker.get("world", [0, 0]))
        x_center, y_center = latest_xy
        
        # 检查是否有有效的中心点
        if x_center == 0 and y_center == 0:
            rospy.loginfo("No valid latest marker position available.")
            return None

        robot_pos_2d = np.array(self.robot_pos[:2])

        candidates = []
        markers = MarkerArray()
        marker_id = 0  # 全局marker ID计数器
        
        # 为每层生成采样点
        for layer in range(num_layers):
            # 计算当前层的半径
            current_radius = base_radius + layer * radius_step
            
            # 生成当前层的均匀角度分布
            theta_list = np.linspace(0, 2*np.pi, num_samples_per_layer, endpoint=False)
            
            for theta in theta_list:
                # 在当前半径和角度上生成采样点
                x = x_center + current_radius * np.cos(theta)
                y = y_center + current_radius * np.sin(theta)

                # 检查是否在障碍物内
                in_obstacle = not self.is_free(x, y, margin=config["margin_marker"])
                # 计算与机器人当前位置的距离
                dist = self.distance(robot_pos_2d, (x, y))

                # 计算评分：距离越近越好，不在障碍物内更好
                score = -w_dist * dist - w_obs * float(in_obstacle)

                candidates.append({"x": x, "y": y, "score": score, "radius": current_radius})

                # -------- Marker 可视化 --------
                marker = Marker()
                marker.header.frame_id = "odom"
                marker.header.stamp = rospy.Time.now()
                marker.ns = "approach_candidates"
                marker.id = marker_id
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position.x = x
                marker.pose.position.y = y
                marker.pose.position.z = 0.1 + layer * 0.05  # 不同层在z方向错开一点，便于可视化
                marker.pose.orientation.w = 1.0
                marker.scale.x = 0.2
                marker.scale.y = 0.2
                marker.scale.z = 0.2
                # 不同层使用不同颜色，便于区分
                hue = (layer / num_layers) if num_layers > 0 else 0
                marker.color.a = 1.0
                marker.color.r = hue  # 随层数变化的红色分量
                marker.color.g = 0.0
                marker.color.b = 1.0 - hue  # 随层数变化的蓝色分量
                markers.markers.append(marker)
                
                marker_id += 1

        if not candidates:
            return None

        # 选择评分最高的点
        candidates.sort(key=lambda c: c["score"], reverse=True)
        best = candidates[0]

        # 更新最佳点的Marker为红色
        for m in markers.markers:
            if abs(m.pose.position.x - best["x"]) < 1e-3 and abs(m.pose.position.y - best["y"]) < 1e-3:
                m.color.r, m.color.g, m.color.b = 1.0, 0.0, 0.0
                # 稍微放大最佳点的marker，使其更明显
                m.scale.x = 0.3
                m.scale.y = 0.3
                m.scale.z = 0.3

        # 发布MarkerArray用于可视化
        self.marker_pub.publish(markers)

        return best

    def if_target_in_obs(self):
        is_free = self.is_free(self.current_target["x"], self.current_target["y"], 0.4)
        in_obstacle = not is_free   # 取反
        if in_obstacle:
            rospy.loginfo("目标点在障碍物内！！")
        return in_obstacle

        
    def should_update_goal(self, threshold=config["update_goal_threshold"]):
        """
        判断是否需要更新目标点
        条件：
        - 没有目标点，或者
        - 导航状态不为1，或者
        - 距离当前目标点小于阈值
        """
        if self.current_target is None:
            return True
        
        if self.if_target_in_obs():
            return True
        
        
        
        if getattr(self, "nav_status", None) != 1:  # 导航未在进行
            return True

        dist = self.distance(self.robot_pos[:2], (self.current_target["x"], self.current_target["y"]))
        if dist < threshold:
            return True

        # 条件 5: 多次未更新，触发强制更新
        self.no_update_count += 1
        if self.no_update_count >= 150:  #5s 
            rospy.loginfo(f"Force update goal after {self.no_update_count} no-update cycles")
            self.no_update_count = 0
            return True


        return False



    def should_update_approach_target(self, threshold_dist=1.5):
        """
        判断是否需要重新生成接近目标点
        返回 True 表示需要更新，False 表示保持原目标点
        并打印导航状态、当前位置、目标位置以及距离调试信息
        """
        # 1. 如果当前没有目标点，肯定需要更新
        if not getattr(self, "current_target", None):
            self.current_target_conf = 0.0  # 初始化置信度
            rospy.loginfo("[ApproachTarget] No current target, need to update.")
            return True

        # 2. 如果目标在障碍物内，也需要更新
        if self.if_target_in_obs():
            rospy.loginfo("[ApproachTarget] Target in obstacle, need to update.")
            return True
        
        
        # 5. 检测同类目标中是否有更高置信度的点
        if getattr(self, "better_now", False):
            self.better_now = False
            rospy.loginfo("[ApproachTarget] Better target detected, updating target.")
            return True

        # 3. 计算距离
        robot_pos_xy = self.robot_pos[:2]
        target_pos_xy = (self.current_target["x"], self.current_target["y"])
        dist_to_target = self.distance(robot_pos_xy, target_pos_xy)

        # 打印调试信息
        rospy.loginfo("[ApproachTarget] nav_status: %s", getattr(self, "nav_status", None))
        rospy.loginfo("[ApproachTarget] Robot position: x=%.3f, y=%.3f", robot_pos_xy[0], robot_pos_xy[1])
        rospy.loginfo("[ApproachTarget] Target position: x=%.3f, y=%.3f", target_pos_xy[0], target_pos_xy[1])
        rospy.loginfo("[ApproachTarget] Distance to target: %.3f", dist_to_target)

        # 4. 根据导航状态判断
        nav_status = getattr(self, "nav_status", None)
        if nav_status == 3:  # 导航结束
            if dist_to_target > 0.4:
                rospy.loginfo("[ApproachTarget] Navigation finished but far from target, updating target.")
                return True
            else:
                rospy.loginfo("[ApproachTarget] Navigation finished and close to target, keep target.")
                return False

        if nav_status == 1:  # 正在导航
            rospy.loginfo("[ApproachTarget] Navigation ongoing, keep target.")
            return False



        # 6. 默认保持原目标点
        rospy.loginfo("[ApproachTarget] Keep current target.")
        return False


    
    def should_update_mark_target(self, threshold=config["update_mark_goal_threshold"]):
        """
        判断是否需要更新目标点
        条件：
        - 没有目标点，或者目标点在障碍物内 → 更新
        - 导航状态不为1 且 距离大于阈值 → 更新
        - 导航状态为3 且 距离大于阈值 → 更新
        - 其他情况 → 不更新
        """
        
        if self.marker_update:
            self.marker_update = False
            return True

        # 没有目标点 或 在障碍物内 → 一定要更新
        if self.current_target is None or self.if_target_in_obs():
            return True

        # 计算距离
        dist = self.distance(self.robot_pos[:2], (self.current_target["x"], self.current_target["y"]))

        # 距离小于阈值 → 不更新
        if dist < threshold:
            return False

        # 导航不为1 且 大于阈值 → 更新
        if getattr(self, "nav_status", None) != 1:
            return True

        # 导航为3 且 大于阈值 → 更新
        if getattr(self, "nav_status", None) == 3:
            return True

        # 其他情况 → 不更新
        return False



    def check_arrival(self, x,y,threshold=config["check_arrival_threshold"]):
        dx = self.robot_pos[0] - x
        dy = self.robot_pos[1] - y
        distance = math.hypot(dx, dy)
        rospy.loginfo(f"[NAVIGATING] 当前距离目标: {distance:.2f} m")
        return distance <= threshold
    

    def cancel_teb_goal(self):
        self.cancel_pub.publish(GoalID())


    def should_start_scan(self):
        if self.last_scan_pos is None:
            self.last_scan_pos = self.robot_pos[:2].copy()
            return False
        dist = np.linalg.norm(self.robot_pos[:2] - self.last_scan_pos)
        return dist >= self.scan_interval

    def start_scan(self):
        rospy.loginfo("进入 SCAN 状态，停止导航")
        # self.cancel_teb_goal()
        self.current_state = DecisionState.SCAN
        self.scan_step = 0
        self.set_turn_target(self.scan_angles[self.scan_step])

    def check_rotation_completed(self):
        return self.state == NavigatorState.IDLE

    def set_turn_target(self, relative_yaw=0.0):
        """
        设置旋转目标 yaw
        relative_yaw: 相对于方向 vector 的偏移角度
        direction: 可选，'left'/'right'/'back'，如果指定，则使用该方向为基准
        """
        if self.exploration_stage["direction"] is not None:
            # dir_vec = self.get_direction_vector(direction)
            dir_vec = self.get_direction_vector(self.exploration_stage["direction"])
            base_yaw = math.atan2(dir_vec[1], dir_vec[0])
        else:
            # 默认使用探索阶段 start_yaw
            base_yaw = self.exploration_stage["start_yaw"]

        self.target_yaw = base_yaw + relative_yaw
        rospy.loginfo(f"设置转向目标角度: {math.degrees(self.target_yaw):.1f}° (基准方向 yaw={math.degrees(base_yaw):.1f}°)")
        self.publish_turn_goal(self.target_yaw)

    def publish_turn_goal(self, yaw):
        quat = tf.transformations.quaternion_from_euler(0, 0, yaw)
        pose = PoseStamped()
        pose.header.stamp = rospy.Time.now()
        pose.header.frame_id = "odom"
        pose.pose.orientation.x = quat[0]
        pose.pose.orientation.y = quat[1]
        pose.pose.orientation.z = quat[2]
        pose.pose.orientation.w = quat[3]
        self.turn_pub.publish(pose)
        self.state = NavigatorState.TURNING



    def update_yaw_with_direction(self, yaw, direction):
        """根据方向修正 yaw"""
        if direction == "left":
            yaw += math.pi / 2
        elif direction == "right":
            yaw -= math.pi / 2
        elif direction == "back":
            yaw -= math.pi
        return yaw


    def get_start_pos(self, last_target_pos, robot_pos):
        """确定探索起点，优先使用上次目标点"""
        if last_target_pos is not None:
            return np.array(last_target_pos)
        return robot_pos[:2].copy()


    def init_exploration_stage(self):
        """初始化或更新 exploration_stage"""
        if not self.task_queue:
            return

        self.current_task = self.task_queue.pop(0)
        direction = self.current_task["direction"]

        if hasattr(self, "exploration_stage") and self.exploration_stage:
            # 已存在 -> 用上次 yaw，修正方向
            prev_yaw = self.exploration_stage["start_yaw"]
            prev_direction = self.exploration_stage["direction"]
            yaw = self.update_yaw_with_direction(prev_yaw, prev_direction)
            start_pos = self.get_start_pos(self.last_target_pos, self.robot_pos)
        else:
            # 第一次初始化
            yaw = self.robot_yaw
            start_pos = self.robot_pos[:2].copy()

        self.exploration_stage = {
            "direction": direction,
            "start_pos": start_pos,
            "start_yaw": yaw,
        }


    # -------------------- 状态机 --------------------
    def state_machine_update(self):
        print("当前状态：", self.current_state, self.nav_status)
        if self.if_init is not True:
            return
        self.publish_exploration_stage_marker() 
        if self.current_state == DecisionState.IDLE:
            if self.task_queue:
                self.init_exploration_stage()
    
                self.detected_targets = []  
                self.current_state = DecisionState.EXPLORING
            else:
                self.current_state = DecisionState.MARK
                

        elif self.current_state == DecisionState.MARK:
            if self.get_nearest_marker():  #如果当前 marker
                best_point = self.select_mark_point()
                if best_point and self.should_update_mark_target():
                    self.current_target = best_point
                    self.publish_goal(best_point["x"], best_point["y"])
                if self.current_target and self.check_arrival(self.current_target["x"], self.current_target["y"]):
                    self.stop_pub.publish(0)
            else:
                rospy.loginfo("当前没marker  切换到 探索 marker状态 ")

                self.current_state = DecisionState.EXP_MARK
        
        elif self.current_state == DecisionState.EXP_MARK:
            if self.get_nearest_marker(): 
                rospy.loginfo("找到marker  探索结束 回到 mark")
                self.current_state = DecisionState.MARK
                self.current_target = None
                self.circular_explore_radius = None  # 重置半径
            else:
                if self.should_update_goal(1.0):
                    if self.last_target_pos is not None:
                        if not hasattr(self, "circular_points") or not self.circular_points:
                            # 从当前半径生成新一批环绕点
                            self.circular_points, used_radius = self.generate_circular_exploration_points(
                                self.last_target_pos,
                                base_radius=config["circle_base_radius"], 
                                radius_step=config["circle_radius_step"],
                                max_rings=config["circle_max_rings"], 
                                points_per_ring=config["circle_points_per_ring"],
                                angle_window=np.deg2rad(30),
                                w_dist=config["circle_w_dist"],
                                w_dir=config["circle_w_dir"], 
                                w_obs=config["circle_w_obs"]
                            )
                            rospy.loginfo(f"生成 {len(self.circular_points)} 个环绕点, 半径 {used_radius:.2f}")
                        # 取一个目标点
                        if self.circular_points:
                            best_point = self.circular_points.pop(0)
                            self.current_target = best_point
                            self.publish_goal(best_point["x"], best_point["y"])
                    else:
                        # 没有 marker 位置就用全局探索兜底
                        best_point = self.select_exploration_point()
                        if best_point:
                            self.current_target = best_point
                            self.publish_goal(best_point["x"], best_point["y"])

                
        elif self.current_state == DecisionState.EXPLORING:
            # 只有在需要时才更新目标点
            if self.should_update_goal(threshold=1.5):
                best_point = self.select_exploration_point()
                if best_point:
                    self.current_target = best_point
                    self.publish_goal(best_point["x"], best_point["y"])
                    # 检测到目标物体时切换到接近阶段
                else:
                    # 没有候选点时，更新探索阶段
                    rospy.loginfo("ERROR !!! No exploration points, move forward and update stage")
            if self.detect_target_object():
                rospy.loginfo("Target object detected, switch to approaching")
                self.current_state = DecisionState.APPROACHING
                self.current_target = None
                
            if self.should_start_scan():
                rospy.loginfo("进入 SCAN 状态")
                # self.cancel_teb_goal()
                self.current_state = DecisionState.SCAN
                self.scan_step = 0
                self.set_turn_target(self.scan_angles[self.scan_step])
                    
        elif self.current_state == DecisionState.SCAN:
            if self.check_rotation_completed():
                self.scan_step += 1
                if self.scan_step < len(self.scan_angles):
                    self.set_turn_target(self.scan_angles[self.scan_step])
                else:
                    rospy.loginfo("扫描完成，返回 EXPLORING")
                    self.last_scan_pos = self.robot_pos[:2].copy()
                    self.current_state = DecisionState.EXPLORING
                    self.current_target = None


        elif self.current_state == DecisionState.APPROACHING:
            # 判断是否需要更新目标点
            if self.should_update_approach_target():
                best_point = self.select_approach_point()  # 封装好的接近点选择函数
                if best_point:
                    self.current_target = best_point
                    self.publish_goal(self.current_target["x"], self.current_target["y"])
                    rospy.loginfo("Updated approaching target")

            if self.current_target:
                # 持续导航到当前目标点
                # 判断是否到达目标点
                dist_to_target = self.distance(self.robot_pos[:2], 
                                            (self.current_target["x"], self.current_target["y"]))
                if dist_to_target <= 0.4 and getattr(self, "nav_status", None) != 1:
                    rospy.loginfo(f"Reached target point ({self.current_target['x']:.2f},{self.current_target['y']:.2f})")
                    self.current_target = None
                    rospy.loginfo("Target object reached, completing task")
                    self.current_state = DecisionState.COMPLETED
                    


        elif self.current_state == DecisionState.COMPLETED:
            rospy.loginfo("Task completed")
            self.current_state = DecisionState.IDLE

        elif self.current_state == DecisionState.ERROR:
            rospy.logwarn("Error state reached")

    # -------------------- 方向向量 --------------------
    def get_direction_vector(self, direction):
        yaw = self.exploration_stage["start_yaw"]
        if direction == "left":
            yaw += math.pi/2
        if direction == "right":
            yaw -= math.pi/2
        if direction == "back":
            yaw -= math.pi
        return np.array([math.cos(yaw), math.sin(yaw)])

    # -------------------- Marker发布 --------------------
    def publish_markers(self, candidates):
        marker_array = MarkerArray()
        for i, c in enumerate(candidates):
            m = Marker()
            m.header.frame_id = "odom"
            m.header.stamp = rospy.Time.now()
            m.ns = "candidates"
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = c["x"]
            m.pose.position.y = c["y"]
            m.pose.position.z = 0.1
            m.scale.x = 0.1
            m.scale.y = 0.1
            m.scale.z = 0.1
            m.color.r = 0.0
            m.color.g = 1.0
            m.color.b = 0.0
            m.color.a = 1.0
            marker_array.markers.append(m)
        self.marker_pub.publish(marker_array)
        
        
    def publish_exploration_stage_marker(self):
        if not self.exploration_stage:
            return

        O = self.exploration_stage["start_pos"]
        dir_vec = self.get_direction_vector(self.exploration_stage["direction"])

        markers = MarkerArray()

        # ---------- 起点 Marker ----------
        marker_start = Marker()
        marker_start.header.frame_id = "odom"
        marker_start.header.stamp = rospy.Time.now()
        marker_start.ns = "exploration"
        marker_start.id = 0
        marker_start.type = Marker.SPHERE
        marker_start.action = Marker.ADD
        marker_start.pose.position.x = O[0]
        marker_start.pose.position.y = O[1]
        marker_start.pose.position.z = 0.1
        marker_start.pose.orientation.w = 1.0
        marker_start.scale.x = 0.3
        marker_start.scale.y = 0.3
        marker_start.scale.z = 0.3
        marker_start.color.a = 1.0
        marker_start.color.r = 0.0
        marker_start.color.g = 1.0
        marker_start.color.b = 0.0
        markers.markers.append(marker_start)

        # ---------- 方向箭头 Marker ----------
        marker_arrow = Marker()
        marker_arrow.header.frame_id = "odom"
        marker_arrow.header.stamp = rospy.Time.now()
        marker_arrow.ns = "exploration"
        marker_arrow.id = 1
        marker_arrow.type = Marker.ARROW
        marker_arrow.action = Marker.ADD
        marker_arrow.pose.position.x = O[0]
        marker_arrow.pose.position.y = O[1]
        marker_arrow.pose.position.z = 0.1
        # 箭头方向用四元数表示
        yaw = math.atan2(dir_vec[1], dir_vec[0])
        q = tf.transformations.quaternion_from_euler(0, 0, yaw)
        marker_arrow.pose.orientation.x = q[0]
        marker_arrow.pose.orientation.y = q[1]
        marker_arrow.pose.orientation.z = q[2]
        marker_arrow.pose.orientation.w = q[3]
        marker_arrow.scale.x = 1.0  # 箭头长度
        marker_arrow.scale.y = 0.1  # 箭头宽度
        marker_arrow.scale.z = 0.1
        marker_arrow.color.a = 1.0
        marker_arrow.color.r = 1.0
        marker_arrow.color.g = 1.0
        marker_arrow.color.b = 0.0
        markers.markers.append(marker_arrow)

        self.marker_pub.publish(markers)

    # -------------------- 主循环 --------------------
    def run(self):
        while not rospy.is_shutdown():
            if self.instruction_state == True:
                self.state_machine_update()
            self.rate.sleep()

if __name__ == "__main__":
    try:
        rospy.sleep(3.0)
        node = DecisionMaker()
        node.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("Decision maker node shutdown")
