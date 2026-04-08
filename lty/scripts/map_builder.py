#!/usr/bin/env python3
import rospy
import tf2_ros
import tf2_sensor_msgs.tf2_sensor_msgs
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import OccupancyGrid, MapMetaData, Odometry
from geometry_msgs.msg import TransformStamped
import sensor_msgs.point_cloud2 as pc2
import numpy as np
from geometry_msgs.msg import TransformStamped

class MapBuilder:
    def __init__(self):
        # 栅格地图参数
        self.resolution = 0.1           # 每格实际尺寸(m)
        self.width = int(30 / self.resolution)   # 栅格地图宽度
        self.height = int(30 / self.resolution)  # 栅格地图高度
        self.dilation_radius = 0.8      # 障碍膨胀半径(m)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()  # 添加TF广播器
        # 初始化栅格地图
        self.grid_map = np.zeros((self.height, self.width), dtype=np.int8)

        # 点云过滤参数
        self.min_height = 0.4
        self.max_height = 0.7
        self.min_distance = 0.1
        self.max_distance = 50.0

        # 最新的点云和里程计
        self.latest_pointcloud = None
        self.latest_odom = None

        # 发布OccupancyGrid
        self.map_pub = rospy.Publisher('/map_2d', OccupancyGrid, queue_size=1)

        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # 订阅点云和里程计
        self.pc_sub = rospy.Subscriber('/magv/scan/3d', PointCloud2, self.pc_callback)
        self.odom_sub = rospy.Subscriber('/magv/odometry/gt', Odometry, self.odom_callback)

        # 地图原点初始化
        self.origin_x = 0.0
        self.origin_y = 0.0

    def odom_callback(self, msg):
        self.latest_odom = msg
        self.publish_map_to_base_link_tf(msg)
        
    
    def publish_map_to_base_link_tf(self, odom):
        """发布从map到magv/base_link的TF变换"""
        transform_stamped = TransformStamped()
        
        transform_stamped.header.stamp = odom.header.stamp
        transform_stamped.header.frame_id = "map"
        transform_stamped.child_frame_id = "magv/base_link"
        
        # 从里程计获取位置和姿态
        transform_stamped.transform.translation.x = odom.pose.pose.position.x
        transform_stamped.transform.translation.y = odom.pose.pose.position.y
        transform_stamped.transform.translation.z = odom.pose.pose.position.z
        transform_stamped.transform.rotation = odom.pose.pose.orientation
        
        # 发布TF变换
        self.tf_broadcaster.sendTransform(transform_stamped)

    def pc_callback(self, msg):
        """只缓存点云数据，不直接更新地图"""
        self.latest_pointcloud = msg

    def world_to_map(self, x, y):
        mx = int((x - self.origin_x) / self.resolution)
        my = int((y - self.origin_y) / self.resolution)
        return mx, my

    def map_to_world(self, cell):
        x = cell[0] * self.resolution + self.origin_x + self.resolution / 2
        y = cell[1] * self.resolution + self.origin_y + self.resolution / 2
        return (x, y)
    
    def is_occupied(self, x, y):
        """
        判断世界坐标 (x, y) 是否在障碍物上
        返回 True 表示被占用/障碍，False 表示空闲
        """
        mx, my = self.world_to_map(x, y)
        if 0 <= mx < self.width and 0 <= my < self.height:
            return self.grid_map[my, mx] > 0  # 大于0表示障碍
        else:
            # 超出地图边界也认为是障碍
            return True

    def add_obstacle_with_dilation(self, x_map, y_map):
        radius = int(self.dilation_radius / self.resolution)
        x_min = max(x_map - radius, 0)
        x_max = min(x_map + radius + 1, self.width)
        y_min = max(y_map - radius, 0)
        y_max = min(y_map + radius + 1, self.height)
        self.grid_map[y_min:y_max, x_min:x_max] = 100

    def clear_map(self):
        self.grid_map.fill(0)

    def points_to_pointcloud2(self, points, frame_id, stamp):
        cloud_msg = PointCloud2()
        cloud_msg.header.stamp = stamp
        cloud_msg.header.frame_id = frame_id
        cloud_msg.height = 1
        cloud_msg.width = points.shape[0]
        cloud_msg.is_dense = True
        cloud_msg.is_bigendian = False

        cloud_msg.fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1)
        ]
        cloud_msg.point_step = 12
        cloud_msg.row_step = cloud_msg.point_step * points.shape[0]
        cloud_msg.data = np.asarray(points, np.float32).tobytes()
        return cloud_msg

    def update_gridmap_from_pointcloud(self, cloud_msg):
        """核心地图更新逻辑"""
        if self.latest_odom is None:
            rospy.logwarn_throttle(1.0, "No odometry received yet.")
            return

        self.clear_map()

        # 地图中心随小车移动
        self.origin_x = self.latest_odom.pose.pose.position.x - (self.width / 2) * self.resolution
        self.origin_y = self.latest_odom.pose.pose.position.y - (self.height / 2) * self.resolution

        # laser_link -> base_link
        try:
            t = self.tf_buffer.lookup_transform('magv/base_link', 'magv/laser_link',
                                                rospy.Time(0), rospy.Duration(0.1))
        except:
            rospy.logwarn("Cannot get laser->base_link transform")
            return
        cloud_base = tf2_sensor_msgs.tf2_sensor_msgs.do_transform_cloud(cloud_msg, t)

        # 转 numpy 并过滤
        points = np.array(list(pc2.read_points(cloud_base, field_names=("x", "y", "z"), skip_nans=True)))
        if points.shape[0] == 0:
            return

        distances = np.linalg.norm(points[:, :2], axis=1)
        valid_mask = (
            (points[:, 2] >= self.min_height) & (points[:, 2] <= self.max_height) &
            (distances >= self.min_distance) & (distances <= self.max_distance)
        )
        points = points[valid_mask]
        if points.shape[0] == 0:
            return

        cloud_filtered = self.points_to_pointcloud2(points, 'magv/base_link', cloud_msg.header.stamp)

        # base_link -> map transform
        base_to_map = TransformStamped()
        base_to_map.header.stamp = cloud_msg.header.stamp
        base_to_map.header.frame_id = "map"
        base_to_map.child_frame_id = "magv/base_link"
        base_to_map.transform.translation.x = self.latest_odom.pose.pose.position.x
        base_to_map.transform.translation.y = self.latest_odom.pose.pose.position.y
        base_to_map.transform.translation.z = self.latest_odom.pose.pose.position.z
        base_to_map.transform.rotation = self.latest_odom.pose.pose.orientation

        cloud_in_map = tf2_sensor_msgs.tf2_sensor_msgs.do_transform_cloud(cloud_filtered, base_to_map)

        # 更新栅格地图
        points_map = np.array(list(pc2.read_points(cloud_in_map, field_names=("x", "y", "z"), skip_nans=True)))
        for pt in points_map:
            x_map, y_map = self.world_to_map(pt[0], pt[1])
            if 0 <= x_map < self.width and 0 <= y_map < self.height:
                self.add_obstacle_with_dilation(x_map, y_map)

        self.publish_gridmap(cloud_msg.header.stamp)

    def update_gridmap(self):
        """外部调用接口 - 用最新点云更新地图"""
        if self.latest_pointcloud is None:
            rospy.logwarn("No pointcloud data available to update gridmap.")
            return
        self.update_gridmap_from_pointcloud(self.latest_pointcloud)

    def publish_gridmap(self, stamp):
        grid_msg = OccupancyGrid()
        grid_msg.header.stamp = stamp
        grid_msg.header.frame_id = 'map'

        grid_msg.info = MapMetaData()
        grid_msg.info.resolution = self.resolution
        grid_msg.info.width = self.width
        grid_msg.info.height = self.height
        grid_msg.info.origin.position.x = self.origin_x
        grid_msg.info.origin.position.y = self.origin_y
        grid_msg.info.origin.orientation.w = 1.0

        grid_msg.data = self.grid_map.flatten(order='C').tolist()
        self.map_pub.publish(grid_msg)

    def run(self):
        rospy.spin()


if __name__ == "__main__":
    rospy.init_node("map_builder", anonymous=True)
    mb = MapBuilder()
    mb.run()
