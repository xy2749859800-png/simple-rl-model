#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist, TransformStamped
from visualization_msgs.msg import Marker
from tf2_ros import TransformBroadcaster

from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import Header


class UGVSimulator(Node):
    def __init__(self):
        super().__init__('ugv_simulator')

        self.subscription = self.create_subscription(Twist, '/car/cmd_vel', self.cmd_callback, 10)
        self.marker_pub = self.create_publisher(Marker, '/car/marker', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.scan_pub = self.create_publisher(LaserScan, '/car/scan', 10)
        self.scan_pc_pub = self.create_publisher(PointCloud2, '/car/scan_points', 10)

        # 初始状态
        self.x = 2.0
        self.y = 2.0
        self.z = 0.1
        self.yaw = 0.0
        self.v_linear = 0.0
        self.v_angular = 0.0

        # LiDAR 参数（360° 单线，6m）
        self.lidar_frame = 'car_lidar_link'
        self.range_min = 0.05
        self.range_max = 6.0
        self.num_rays = 360
        self.angle_min = -math.pi
        self.angle_max = math.pi
        self.angle_increment = (self.angle_max - self.angle_min) / self.num_rays

        self.lidar_offset_x = 0.2
        self.lidar_offset_y = 0.0
        self.lidar_offset_z = 0.2

        # ====== 方案A：从 map_pub 获取地图 ======
        self.map_points = None
        self.map_sub = self.create_subscription(PointCloud2, '/global_map_raw', self.map_callback, 10)
        self.get_logger().info('ugv_sim: 等待地图数据 /global_map_raw ...')

        self.timer = self.create_timer(1.0 / 30.0, self.update_state)

    def map_callback(self, msg: PointCloud2):
        if self.map_points is not None:
            return

        arr = np.frombuffer(msg.data, dtype=np.float32)
        if arr.size % 3 != 0:
            self.get_logger().error('ugv_sim: /global_map_raw 数据长度不是3的倍数，无法解析为xyz点云')
            return

        self.map_points = arr.reshape((-1, 3)).copy()
        self.get_logger().info(f'ugv_sim: 地图数据已接收，点数: {self.map_points.shape[0]}')

    def cmd_callback(self, msg: Twist):
        self.v_linear = msg.linear.x
        self.v_angular = msg.angular.z

    def update_state(self):
        if self.map_points is None:
            return

        dt = 1.0 / 30.0
        self.yaw += self.v_angular * dt
        self.x += self.v_linear * math.cos(self.yaw) * dt
        self.y += self.v_linear * math.sin(self.yaw) * dt

        now = self.get_clock().now().to_msg()

        # TF: map -> car_base_link
        base_tf = TransformStamped()
        base_tf.header.stamp = now
        base_tf.header.frame_id = 'map'
        base_tf.child_frame_id = 'car_base_link'
        base_tf.transform.translation.x = float(self.x)
        base_tf.transform.translation.y = float(self.y)
        base_tf.transform.translation.z = float(self.z)
        base_tf.transform.rotation.z = float(math.sin(self.yaw / 2.0))
        base_tf.transform.rotation.w = float(math.cos(self.yaw / 2.0))
        self.tf_broadcaster.sendTransform(base_tf)

        # TF: car_base_link -> car_lidar_link
        lidar_tf = TransformStamped()
        lidar_tf.header.stamp = now
        lidar_tf.header.frame_id = 'car_base_link'
        lidar_tf.child_frame_id = self.lidar_frame
        lidar_tf.transform.translation.x = float(self.lidar_offset_x)
        lidar_tf.transform.translation.y = float(self.lidar_offset_y)
        lidar_tf.transform.translation.z = float(self.lidar_offset_z)
        lidar_tf.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(lidar_tf)

        # Marker（保持你原有设置）
        marker = Marker()
        stamp = self.get_clock().now().to_msg()
        marker.header.stamp = stamp          # 重要：加时间戳
        marker.header.frame_id = "car_base_link"
        marker.ns = "ugv"
        marker.id = 0
        marker.type = Marker.MESH_RESOURCE
        marker.action = Marker.ADD
        marker.mesh_resource = "package://simple_sim/models/ugv_model.stl"

        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.707
        marker.pose.orientation.w = 0.707

        marker.scale.x = 1.0
        marker.scale.y = 1.0
        marker.scale.z = 1.0

        marker.color.a = 1.0
        marker.color.r = 0.0
        marker.color.g = 0.0
        marker.color.b = 1.0

        self.marker_pub.publish(marker)

        # 发布激光雷达（保持你原有算法）
        self.publish_lidar(now)

    def publish_lidar(self, stamp):
        cos_y = math.cos(self.yaw)
        sin_y = math.sin(self.yaw)

        lidar_wx = self.x + self.lidar_offset_x * cos_y - self.lidar_offset_y * sin_y
        lidar_wy = self.y + self.lidar_offset_x * sin_y + self.lidar_offset_y * cos_y
        lidar_wz = self.z + self.lidar_offset_z

        # 粗筛：7m内
        dx_all = self.map_points[:, 0] - lidar_wx
        dy_all = self.map_points[:, 1] - lidar_wy
        dist_all = np.sqrt(dx_all ** 2 + dy_all ** 2)
        pts = self.map_points[dist_all < (self.range_max + 1.0)]
        if pts.shape[0] == 0:
            return

        # 高度过滤
        dz = np.abs(pts[:, 2] - lidar_wz)
        pts = pts[dz < 0.8]
        if pts.shape[0] == 0:
            return

        dx = pts[:, 0] - lidar_wx
        dy = pts[:, 1] - lidar_wy

        lx = dx * cos_y + dy * sin_y
        ly = -dx * sin_y + dy * cos_y

        r = np.sqrt(lx ** 2 + ly ** 2)
        angles = np.arctan2(ly, lx)

        mask_r = (r >= self.range_min) & (r <= self.range_max)
        r = r[mask_r]
        angles = angles[mask_r]
        if r.shape[0] == 0:
            return

        ray_indices = ((angles - self.angle_min) / self.angle_increment).astype(np.int32)
        ray_indices = np.clip(ray_indices, 0, self.num_rays - 1)

        ranges = np.full(self.num_rays, float('inf'), dtype=np.float32)
        np.minimum.at(ranges, ray_indices, r)

        # LaserScan
        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = self.lidar_frame
        scan.angle_min = float(self.angle_min)
        scan.angle_max = float(self.angle_max)
        scan.angle_increment = float(self.angle_increment)
        scan.range_min = float(self.range_min)
        scan.range_max = float(self.range_max)
        scan.ranges = [float(x) if np.isfinite(x) else float('inf') for x in ranges]
        self.scan_pub.publish(scan)

        # scan_points 点云
        hit_mask = np.isfinite(ranges)
        hit_idx = np.where(hit_mask)[0]
        hit_ranges = ranges[hit_idx]
        hit_angles = self.angle_min + hit_idx * self.angle_increment

        pc_x = hit_ranges * np.cos(hit_angles)
        pc_y = hit_ranges * np.sin(hit_angles)
        pc_z = np.zeros_like(pc_x)
        points = np.stack([pc_x, pc_y, pc_z], axis=1).astype(np.float32)

        if points.shape[0] > 0:
            pc2 = PointCloud2()
            pc2.header = Header()
            pc2.header.stamp = stamp
            pc2.header.frame_id = self.lidar_frame
            pc2.height = 1
            pc2.width = points.shape[0]
            pc2.fields = [
                PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            ]
            pc2.is_bigendian = False
            pc2.point_step = 12
            pc2.row_step = 12 * pc2.width
            pc2.is_dense = True
            pc2.data = points.tobytes()
            self.scan_pc_pub.publish(pc2)


def main(args=None):
    rclpy.init(args=args)
    node = UGVSimulator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()