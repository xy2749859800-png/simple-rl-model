#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 使用经典的 Pure Pursuit (纯跟踪算法)

import rclpy
from rclpy.node import Node
import math
import numpy as np

from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from tf2_ros import Buffer, TransformListener

class UGVController(Node):
    def __init__(self):
        super().__init__('ugv_controller')

        # 订阅路径
        self.sub_path = self.create_subscription(Path, '/ugv/path', self.path_cb, 10)
        
        # 发布控制指令
        self.pub_cmd = self.create_publisher(Twist, '/car/cmd_vel', 10)

        # TF (获取自身位置)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 控制参数
        self.lookahead_dist = 1.0  # 前视距离 (米)
        self.target_speed = 1.0    # 直线速度 (m/s)
        self.k_p = 2.0             # 转向增益

        self.current_path = [] # 存储 [(x,y), ...]
        self.is_tracking = False

        # 20Hz 控制循环
        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info('UGV 轨迹跟踪控制器已启动！等待路径...')

    def path_cb(self, msg):
        # 收到新路径，解析并开始跟踪
        self.current_path = []
        for p in msg.poses:
            self.current_path.append((p.pose.position.x, p.pose.position.y))
        
        if len(self.current_path) > 0:
            self.is_tracking = True
            self.get_logger().info(f'收到新路径，长度: {len(self.current_path)}，开始跟踪！')

    def control_loop(self):
        if not self.is_tracking or not self.current_path:
            return

        # 1. 获取小车当前位姿
        try:
            tf = self.tf_buffer.lookup_transform('map', 'car_base_link', rclpy.time.Time())
            car_x = tf.transform.translation.x
            car_y = tf.transform.translation.y
            # 计算当前朝向 (Yaw)
            q = tf.transform.rotation
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            car_yaw = math.atan2(siny_cosp, cosy_cosp)
        except Exception:
            return

        # 2. 寻找前视点 (Pure Pursuit 核心)
        target_point = None
        closest_dist = float('inf')
        closest_idx = -1

        # 先找到离车最近的路点索引
        for i, (px, py) in enumerate(self.current_path):
            d = math.hypot(px - car_x, py - car_y)
            if d < closest_dist:
                closest_dist = d
                closest_idx = i

        # 从最近点往后找，找到第一个距离 > lookahead_dist 的点
        for i in range(closest_idx, len(self.current_path)):
            px, py = self.current_path[i]
            d = math.hypot(px - car_x, py - car_y)
            if d > self.lookahead_dist:
                target_point = (px, py)
                break
        
        # 如果找不到（说明快到终点了），就取最后一个点
        if target_point is None:
            target_point = self.current_path[-1]
            dist_to_end = math.hypot(target_point[0] - car_x, target_point[1] - car_y)
            # 如果离终点很近，停车
            if dist_to_end < 0.2:
                self.stop_car()
                self.is_tracking = False
                self.get_logger().info('到达终点！')
                return

        # 3. 计算控制律
        tx, ty = target_point
        # 目标点在车身坐标系下的角度 alpha
        # alpha = atan2(dy, dx) - car_yaw
        angle_to_target = math.atan2(ty - car_y, tx - car_x)
        alpha = angle_to_target - car_yaw

        # 归一化角度到 -pi ~ pi
        while alpha > math.pi: alpha -= 2*math.pi
        while alpha < -math.pi: alpha += 2*math.pi

        # 转向角控制 (P控制器)
        ang_vel = alpha * self.k_p
        
        # 简单的限幅
        ang_vel = max(-2.0, min(2.0, ang_vel))

        # 4. 发布指令
        cmd = Twist()
        cmd.linear.x = self.target_speed
        cmd.angular.z = ang_vel
        self.pub_cmd.publish(cmd)

    def stop_car(self):
        cmd = Twist()
        self.pub_cmd.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = UGVController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()