#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
import math
import numpy as np

from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from tf2_ros import Buffer, TransformListener

class UAVController(Node):
    def __init__(self):
        super().__init__('uav_controller')

        self.sub_path = self.create_subscription(Path, '/uav/path', self.path_cb, 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 3D 跟踪参数
        self.lookahead_dist = 0.8  # 前视距离
        self.kp_pos = 1.5          # 位置比例增益
        self.kp_yaw = 2.0          # 航向比例增益
        self.max_speed = 1.0       # 最大飞行速度

        self.path = []
        self.is_tracking = False

        self.timer = self.create_timer(0.05, self.control_loop) # 20Hz
        self.get_logger().info('UAV 3D 控制器就绪...')

    def path_cb(self, msg):
        self.path = []
        for p in msg.poses:
            self.path.append([p.pose.position.x, p.pose.position.y, p.pose.position.z])
        
        if len(self.path) > 0:
            self.is_tracking = True
            self.get_logger().info(f'收到 3D 路径，点数: {len(self.path)}')

    def control_loop(self):
        if not self.is_tracking or not self.path:
            return

        # 1. 获取自身状态
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            cur_pos = np.array([tf.transform.translation.x, 
                                tf.transform.translation.y, 
                                tf.transform.translation.z])
            
            # 计算当前 Yaw
            q = tf.transform.rotation
            cur_yaw = math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0 - 2.0*(q.y*q.y + q.z*q.z))
        except Exception:
            return

        # 2. 寻找 3D Lookahead Point
        target = None
        closest_dist = float('inf')
        closest_idx = -1

        # 找最近点
        for i, pt in enumerate(self.path):
            d = np.linalg.norm(np.array(pt) - cur_pos)
            if d < closest_dist:
                closest_dist = d
                closest_idx = i
        
        # 找前视点
        for i in range(closest_idx, len(self.path)):
            d = np.linalg.norm(np.array(self.path[i]) - cur_pos)
            if d > self.lookahead_dist:
                target = np.array(self.path[i])
                break
        
        # 终点处理
        if target is None:
            target = np.array(self.path[-1])
            dist_to_end = np.linalg.norm(target - cur_pos)
            if dist_to_end < 0.1: # 到达判断
                self.is_tracking = False
                self.stop()
                self.get_logger().info('到达目标点！')
                return

        # 3. 计算世界坐标系下的期望速度矢量
        err_vec = target - cur_pos
        # P 控制器：速度与误差成正比
        v_world = err_vec * self.kp_pos
        
        # 限速
        v_norm = np.linalg.norm(v_world)
        if v_norm > self.max_speed:
            v_world = v_world / v_norm * self.max_speed

        # 4. 坐标系转换：世界系 -> 机体系
        # uav_sim 接收的是相对于机头的 vx, vy
        # rotation matrix (2D yaw only is enough for this sim)
        c = math.cos(cur_yaw)
        s = math.sin(cur_yaw)
        
        # v_body_x =  v_world_x * cos + v_world_y * sin
        # v_body_y = -v_world_x * sin + v_world_y * cos
        v_body_x =  v_world[0] * c + v_world[1] * s
        v_body_y = -v_world[0] * s + v_world[1] * c
        v_body_z =  v_world[2]  # Z轴直接对应

        # 5. 计算期望 Yaw Rate (让机头始终朝向目标)
        # 期望朝向
        yaw_target = math.atan2(err_vec[1], err_vec[0])
        yaw_err = yaw_target - cur_yaw
        
        # 角度归一化 (-pi ~ pi)
        while yaw_err > math.pi: yaw_err -= 2*math.pi
        while yaw_err < -math.pi: yaw_err += 2*math.pi
        
        w_z = yaw_err * self.kp_yaw

        # 6. 发送指令
        cmd = Twist()
        cmd.linear.x = float(v_body_x)
        cmd.linear.y = float(v_body_y)
        cmd.linear.z = float(v_body_z)
        cmd.angular.z = float(w_z)
        self.pub_cmd.publish(cmd)

    def stop(self):
        self.pub_cmd.publish(Twist())

def main(args=None):
    rclpy.init(args=args)
    node = UAVController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()