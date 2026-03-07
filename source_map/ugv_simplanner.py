#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
import math
import numpy as np

from geometry_msgs.msg import PoseStamped, Pose
from nav_msgs.msg import Path
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener

class UGVPlanner(Node):
    def __init__(self):
        super().__init__('ugv_simplanner')

        # 订阅 RViz 的 2D Goal Pose
        self.sub_goal = self.create_subscription(
            PoseStamped,
            '/goal_pose',
            self.goal_cb,
            10
        )

        # 发布规划出的轨迹 (Path)
        self.pub_path = self.create_publisher(Path, '/ugv/path', 10)

        # TF 监听 (为了获取小车当前位置作为起点)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.get_logger().info('UGV simPlanner 已启动！请在 RViz 中使用 "2D Goal Pose" 点击目标点...')

    def goal_cb(self, msg):
        # 1. 获取小车当前位置 (作为起点)
        try:
            # 查 map -> car_base_link 的最新变换
            tf = self.tf_buffer.lookup_transform(
                'map', 'car_base_link', rclpy.time.Time())
            start_x = tf.transform.translation.x
            start_y = tf.transform.translation.y
        except Exception as e:
            self.get_logger().warn(f'无法获取小车位置，无法规划: {e}')
            return

        target_x = msg.pose.position.x
        target_y = msg.pose.position.y

        self.get_logger().info(f'收到目标点: ({target_x:.2f}, {target_y:.2f})，正在生成 S 型曲线...')

        # 2. 生成 S 型曲线 (基于正弦波叠加)
        # 建立局部坐标系：起点到终点的连线为 U 轴，垂直方向为 V 轴
        dx = target_x - start_x
        dy = target_y - start_y
        dist = math.sqrt(dx*dx + dy*dy)
        angle = math.atan2(dy, dx)

        # 生成 100 个点
        poses = []
        steps = 100
        for i in range(steps + 1):
            t = i / float(steps)  # 0.0 ~ 1.0
            
            # 在连线方向前进 (u)
            u = dist * t
            
            # 在垂直方向加一个正弦波 (v) -> 形成 S 型
            # 幅度设为距离的 0.2 倍，做一个完整的正弦周期 (0 ~ 2pi)
            v = (dist * 0.2) * math.sin(t * 2 * math.pi)

            # 旋转回地图坐标系 (x, y)
            # x = start_x + u * cos - v * sin
            # y = start_y + u * sin + v * cos
            x = start_x + u * math.cos(angle) - v * math.sin(angle)
            y = start_y + u * math.sin(angle) + v * math.cos(angle)

            # 构建 Pose 对象
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0
            # 这里姿态(quaternion)我们暂时不计算，控制器只关心位置
            poses.append(pose)

        # 3. 发布路径
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = 'map'
        path_msg.poses = poses
        
        self.pub_path.publish(path_msg)
        self.get_logger().info('S 型轨迹已发布！')

def main(args=None):
    rclpy.init(args=args)
    node = UGVPlanner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()