#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist, TransformStamped
from visualization_msgs.msg import Marker
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster


class UAVSimulator(Node):
    def __init__(self):
        super().__init__('uav_simulator')

        # 1) 控制输入
        self.subscription = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_callback, 10
        )

        # 2) 可视化
        self.marker_pub = self.create_publisher(Marker, '/uav/marker', 10)

        # 3) 双深度相机输出
        self.cam_front_pub = self.create_publisher(PointCloud2, '/uav/camera_front/depth/points', 10)
        self.cam_down_pub = self.create_publisher(PointCloud2, '/uav/camera_down/depth/points', 10)

        # 4) TF
        self.tf_broadcaster = TransformBroadcaster(self)

        # 初始位姿
        self.x = 0.0
        self.y = 0.0
        self.z = 1.0
        self.yaw = 0.0

        # 当前速度
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.wz = 0.0

        # ====== 方案A：订阅 map_pub 的原始地图 ======
        self.map_points = None
        self.map_sub = self.create_subscription(
            PointCloud2, '/global_map_raw', self.map_callback, 10
        )
        self.get_logger().info('uav_sim: 等待地图数据 /global_map_raw ...')

        # 30Hz 主循环
        self.timer = self.create_timer(1.0 / 30.0, self.update_state)
        self.get_logger().info('无人机模拟器已启动（双深度相机仿真，方案A地图源）')

    def map_callback(self, msg: PointCloud2):
        # 只接收一次（map_pub 会周期发，防止后启动错过）
        if self.map_points is not None:
            return

        arr = np.frombuffer(msg.data, dtype=np.float32)
        if arr.size % 3 != 0:
            self.get_logger().error('uav_sim: /global_map_raw 数据长度不是3的倍数，无法解析为xyz点云')
            return

        self.map_points = arr.reshape((-1, 3)).copy()
        self.get_logger().info(f'uav_sim: 地图数据已接收，点数: {self.map_points.shape[0]}')

    def cmd_callback(self, msg: Twist):
        self.vx = msg.linear.x
        self.vy = msg.linear.y
        self.vz = msg.linear.z
        self.wz = msg.angular.z

    def update_state(self):
        # 地图未到：不发布相机点云，但也可以选择仍发布 TF/Marker
        if self.map_points is None:
            return

        dt = 1.0 / 30.0

        # ====== 关键：本帧统一 stamp（修复 RViz TF/MessageFilter 丢包）======
        stamp = self.get_clock().now().to_msg()

        # 运动学积分（保持你原来的逻辑）
        global_vx = self.vx * math.cos(self.yaw) - self.vy * math.sin(self.yaw)
        global_vy = self.vx * math.sin(self.yaw) + self.vy * math.cos(self.yaw)

        self.x += global_vx * dt
        self.y += global_vy * dt
        self.z += self.vz * dt
        self.yaw += self.wz * dt
        if self.z < 0.0:
            self.z = 0.0

        # TF：map -> base_link
        self.pub_tf(stamp, 'map', 'base_link',
                    [self.x, self.y, self.z],
                    [0.0, 0.0, math.sin(self.yaw / 2.0), math.cos(self.yaw / 2.0)])

        # 相机 TF：base_link -> camera_front_link / camera_down_link
        self.pub_tf(stamp, 'base_link', 'camera_front_link', [0.1, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        self.pub_tf(stamp, 'base_link', 'camera_down_link', [0.0, 0.0, -0.05], [0.0, 0.707, 0.0, 0.707])

        # Marker（模型）
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = "base_link"
        marker.ns = "uav"
        marker.id = 0
        marker.type = Marker.MESH_RESOURCE
        marker.action = Marker.ADD
        marker.mesh_resource = "package://simple_sim/models/uav_model.stl"

        # 姿态修正（保持你原参数）
        marker.pose.orientation.x = 0.5
        marker.pose.orientation.y = 0.5
        marker.pose.orientation.z = 0.5
        marker.pose.orientation.w = 0.5

        # 大小修正（保持你原参数）
        marker.scale.x = 2.0
        marker.scale.y = 2.0
        marker.scale.z = 2.0

        # 颜色（红）
        marker.color.a = 1.0
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0

        self.marker_pub.publish(marker)

        # ====== 双深度相机仿真 ======
        self.simulate_realsense(
            stamp=stamp,
            frame_id='camera_front_link',
            pub=self.cam_front_pub,
            fov_w=87.0, fov_h=58.0,
            dist_min=0.2, dist_max=4.5,
            camera_type='front'
        )

        self.simulate_realsense(
            stamp=stamp,
            frame_id='camera_down_link',
            pub=self.cam_down_pub,
            fov_w=87.0, fov_h=58.0,
            dist_min=0.2, dist_max=3.0,
            camera_type='down'
        )

    def pub_tf(self, stamp, parent, child, trans, rot):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = parent
        t.child_frame_id = child
        t.transform.translation.x = float(trans[0])
        t.transform.translation.y = float(trans[1])
        t.transform.translation.z = float(trans[2])
        t.transform.rotation.x = float(rot[0])
        t.transform.rotation.y = float(rot[1])
        t.transform.rotation.z = float(rot[2])
        t.transform.rotation.w = float(rot[3])
        self.tf_broadcaster.sendTransform(t)

    def simulate_realsense(self, stamp, frame_id, pub, fov_w, fov_h, dist_min, dist_max, camera_type):
        # 世界点相对无人机的位移向量（世界坐标差）
        d_vec = self.map_points - np.array([self.x, self.y, self.z], dtype=np.float32)

        dist_sq = np.sum(d_vec ** 2, axis=1)
        mask_range = (dist_sq < dist_max ** 2) & (dist_sq > dist_min ** 2)
        candidate = d_vec[mask_range]
        if candidate.shape[0] == 0:
            return

        # 世界 -> 机身（逆yaw）
        cos_yaw = math.cos(self.yaw)
        sin_yaw = math.sin(self.yaw)

        body_x = candidate[:, 0] * cos_yaw + candidate[:, 1] * sin_yaw
        body_y = -candidate[:, 0] * sin_yaw + candidate[:, 1] * cos_yaw
        body_z = candidate[:, 2]

        # 机身 -> 相机（保持你原来的 down 映射）
        if camera_type == 'front':
            cam_x, cam_y, cam_z = body_x, body_y, body_z
        else:
            # 下视相机：等价于在 base_link 上做 Pitch = -90deg
            # 我们希望相机坐标系满足：cam_x 是“光轴/深度方向”（向下看时就是朝 -body_z）
            #                       cam_y 左
            #                       cam_z 上
            #
            # 旋转（body -> camera_down）可写成：
            # cam_x = -body_z
            # cam_y =  body_y
            # cam_z = -body_x
            #
            # 这个版本会把“机头方向(body_x)”映射成相机的“负上方向”，避免你看到点云跑到机体上方的错觉。
            cam_x = -body_z
            cam_y = body_y
            cam_z = body_x

        # FOV 裁剪（针孔模型）
        with np.errstate(divide='ignore', invalid='ignore'):
            tan_h_angle = np.abs(cam_y / cam_x)
            tan_v_angle = np.abs(cam_z / cam_x)

        limit_w = math.tan(math.radians(fov_w / 2.0))
        limit_h = math.tan(math.radians(fov_h / 2.0))

        mask_fov = (cam_x > 0.0) & (tan_h_angle < limit_w) & (tan_v_angle < limit_h)
        if not np.any(mask_fov):
            return

        final_points = np.column_stack((cam_x[mask_fov], cam_y[mask_fov], cam_z[mask_fov])).astype(np.float32)
        self.publish_point_cloud(pub=pub, frame_id=frame_id, stamp=stamp, points=final_points)

    def publish_point_cloud(self, pub, frame_id, stamp, points: np.ndarray):
        msg = PointCloud2()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id

        msg.height = 1
        msg.width = points.shape[0]
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * msg.width
        msg.is_dense = True
        msg.data = points.tobytes()
        pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = UAVSimulator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()