#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import String

class CmdVelArbitrator:
    def __init__(self):
        rospy.init_node('cmd_vel_arbitrator', anonymous=True)
        
        # 状态变量
        self.angle_controller_state = "idle"  # 默认空闲状态
        self.teb_cmd = Twist()
        self.angle_cmd = Twist()
        
        # 订阅器
        # 订阅角度控制器的状态
        rospy.Subscriber('/navigation/status', String, self.status_callback)
        # 订阅角度控制器的速度指令
        rospy.Subscriber('/angle_controller/cmd_vel', Twist, self.angle_cmd_callback)
        # 订阅TebLocalPlanner的速度指令（默认话题，根据实际配置修改）
        rospy.Subscriber('/teb_local_planner/cmd_vel', Twist, self.teb_cmd_callback)
        
        # 发布最终的速度指令到底盘
        self.cmd_vel_pub = rospy.Publisher(
            '/magv/omni_drive_controller/cmd_vel', 
            Twist, 
            queue_size=10
        )
        
        # 控制循环频率
        self.rate = rospy.Rate(20)  # 与角度控制器保持一致
        rospy.loginfo("速度指令仲裁节点已启动")

    def status_callback(self, msg):
        """更新角度控制器的状态"""
        self.angle_controller_state = msg.data
        # 可选：打印状态切换信息
        rospy.loginfo(f"角度控制器状态: {self.angle_controller_state}")

    def angle_cmd_callback(self, msg):
        """缓存角度控制器的速度指令"""
        self.angle_cmd = msg

    def teb_cmd_callback(self, msg):
        """缓存Teb的速度指令"""
        self.teb_cmd = msg

    def run(self):
        """主循环：根据状态选择转发的指令"""
        while not rospy.is_shutdown():
            # 决策逻辑：如果角度控制器在转向，则使用其指令；否则使用Teb的指令
            if self.angle_controller_state == "turning":
                selected_cmd = self.angle_cmd
                # 可选：添加调试信息
                rospy.loginfo("使用角度控制器的指令")
            else:
                selected_cmd = self.teb_cmd
                # 可选：添加调试信息
                rospy.loginfo("使用Teb的指令")
            
            # 发布选中的指令
            self.cmd_vel_pub.publish(selected_cmd)
            self.rate.sleep()

if __name__ == '__main__':
    try:
        arbitrator = CmdVelArbitrator()
        arbitrator.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("仲裁节点已停止")
    except Exception as e:
        rospy.logfatal(f"仲裁节点启动失败: {str(e)}")
    