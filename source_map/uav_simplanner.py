#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
import math
import numpy as np

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from tf2_ros import Buffer, TransformListener

class UAVPlanner(Node):
    def __init__(self):
        super().__init__('uav_simplanner')

        # 订阅 RViz 的 2D Goal
        self.sub_goal = self.create_subscription(PoseStamped, '/goal_pose', self.goal_cb, 10)
        self.pub_path = self.create_publisher(Path, '/uav/path', 10)

        # TF 监听
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 参数修改：目标高度设为 5.0 米
        self.target_height = 5.0  
        
        self.get_logger().info('UAV 3D Straight Planner 已启动！请在 RViz 地面点击目标...')

    def goal_cb(self, msg):
        # 1. 获取无人机当前位置 (起点)
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            start_x = tf.transform.translation.x
            start_y = tf.transform.translation.y
            start_z = tf.transform.translation.z
        except Exception:
            self.get_logger().warn('无法获取无人机 TF，忽略指令')
            return

        # 终点 (RViz点的地面坐标 + 预设高度)
        end_x = msg.pose.position.x
        end_y = msg.pose.position.y
        end_z = self.target_height

        self.get_logger().info(f'生成 3D 直线: ({start_x:.1f},{start_y:.1f},{start_z:.1f}) -> ({end_x:.1f},{end_y:.1f},{end_z:.1f})')

        # 2. 生成 3D 直线
        dx = end_x - start_x
        dy = end_y - start_y
        dz = end_z - start_z
        
        xy_dist = math.sqrt(dx*dx + dy*dy)
        yaw = math.atan2(dy, dx) # 航向角

        poses = []
        steps = 100 # 采样点数
        
        for i in range(steps + 1):
            t = i / float(steps) # 0.0 ~ 1.0
            
            # --- 核心修改：纯直线插值 ---
            
            # 1. 前进分量 (Linear)
            u = xy_dist * t
            
            # 2. 水平摆动分量 (v=0，不做 S 型)
            v = 0.0
            
            # 3. 高度分量 (Linear，不做平滑起降，也就是几何直线)
            w = start_z + dz * t

            # 4. 旋转回世界坐标系
            map_x = start_x + u * math.cos(yaw) - v * math.sin(yaw)
            map_y = start_y + u * math.sin(yaw) + v * math.cos(yaw)
            map_z = w

            # 组装 Pose
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.pose.position.x = map_x
            pose.pose.position.y = map_y
            pose.pose.position.z = map_z
            poses.append(pose)

        # 3. 发布 Path
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = 'map'
        path_msg.poses = poses
        
        self.pub_path.publish(path_msg)

def main(args=None):
    rclpy.init(args=args)
    node = UAVPlanner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()