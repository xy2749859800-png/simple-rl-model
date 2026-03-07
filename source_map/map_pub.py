#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
import random
import struct
import math

from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


class EgoPlannerForest(Node):
    def __init__(self):
        super().__init__('ego_forest_server')

        # 给 RViz 看（2s一次就够）
        self.pub_visual = self.create_publisher(PointCloud2, '/global_map', 10)
        # 给 uav/ugv 用（必须持续发，避免后启动错过）
        self.pub_raw = self.create_publisher(PointCloud2, '/global_map_raw', 10)

        # --- EgoPlanner 风格参数 ---
        self.map_size = 40.0
        self.obs_num = 300
        self.resolution = 0.1

        self.points_data = self.generate_forest()
        self.get_logger().info(f'随机森林地图已生成，点数: {len(self.points_data)}')

        # 缓存打包后的二进制数据（避免每次 timer 都 struct.pack，省CPU）
        self._pc2_msg = self._build_pointcloud2(self.points_data, frame_id='map')

        # 定时发布
        self.timer_visual = self.create_timer(2.0, self.timer_visual_cb)
        self.timer_raw = self.create_timer(1.0, self.timer_raw_cb)  # 1Hz 给传感器节点

    def generate_forest(self):
        points = []
        bound = self.map_size / 2.0

        # 圆柱体森林（表面点）
        random.seed(666)
        for _ in range(self.obs_num):
            cx = random.uniform(-bound, bound)
            cy = random.uniform(-bound, bound)
            if abs(cx) < 2.0 and abs(cy) < 2.0:
                continue

            radius = random.uniform(0.2, 0.8)
            height = random.uniform(1.5, 4.0)

            z_steps = int(height / self.resolution)
            circumference = 2 * math.pi * radius
            angle_steps = max(8, int(circumference / self.resolution))

            for iz in range(z_steps):
                z = iz * self.resolution
                for i_theta in range(angle_steps):
                    theta = (i_theta / angle_steps) * 2 * math.pi
                    x = cx + radius * math.cos(theta)
                    y = cy + radius * math.sin(theta)
                    points.append([x, y, z])

        return points

    def _build_pointcloud2(self, points, frame_id='map'):
        msg = PointCloud2()
        msg.header = Header()
        msg.header.frame_id = frame_id

        msg.height = 1
        msg.width = len(points)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True

        buffer = []
        for p in points:
            buffer.append(struct.pack('fff', float(p[0]), float(p[1]), float(p[2])))
        msg.data = b''.join(buffer)
        return msg

    def timer_visual_cb(self):
        self._pc2_msg.header.stamp = self.get_clock().now().to_msg()
        self.pub_visual.publish(self._pc2_msg)

    def timer_raw_cb(self):
        self._pc2_msg.header.stamp = self.get_clock().now().to_msg()
        self.pub_raw.publish(self._pc2_msg)


def main(args=None):
    rclpy.init(args=args)
    node = EgoPlannerForest()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()