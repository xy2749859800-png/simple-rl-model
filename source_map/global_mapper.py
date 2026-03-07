#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 保存命令：ros2 service call /global_mapper/save_jpg example_interfaces/srv/Trigger {}
import rclpy
from rclpy.node import Node
import numpy as np
import os
from datetime import datetime
from PIL import Image

from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from example_interfaces.srv import Trigger

class GlobalMapper(Node):
    def __init__(self):
        super().__init__('global_mapper')

        # === 全局地图参数 ===
        self.map_size_x = 50.0
        self.map_size_y = 50.0
        self.resolution = 0.20

        # 导出设置
        default_path = os.path.join(os.path.expanduser('~'), 'ws', 'mappic')
        self.declare_parameter('save_dir', default_path)
        self.scale_factor = 10 

        self.width = int(self.map_size_x / self.resolution)
        self.height = int(self.map_size_y / self.resolution)
        
        self.origin_x = -self.map_size_x / 2.0
        self.origin_y = -self.map_size_y / 2.0

        # 数据存储
        self.global_grid = np.zeros((self.height, self.width), dtype=np.uint8)
        self.global_esdf = np.full((self.height, self.width), np.inf, dtype=np.float32)

        # IO
        self.sub = self.create_subscription(OccupancyGrid, '/uav_esdf/occ_grid', self.local_map_cb, 10)
        
        self.pub_map = self.create_publisher(OccupancyGrid, '/global_mapper/full_map', 1)
        self.pub_esdf = self.create_publisher(PointCloud2, '/global_mapper/global_esdf_cloud', 1)
        
        # 1Hz 发布频率（同时也做 ESDF 更新）
        self.timer = self.create_timer(1.0, self.update_and_publish)
        
        self.save_srv = self.create_service(Trigger, '/global_mapper/save_jpg', self.handle_save)

        self.get_logger().info(f'全局拼接器+ESDF计算器启动! 画布: {self.width}x{self.height}')

    def local_map_cb(self, msg: OccupancyGrid):
        local_w = msg.info.width
        local_h = msg.info.height
        local_origin_x = msg.info.origin.position.x
        local_origin_y = msg.info.origin.position.y

        local_data = np.array(msg.data, dtype=np.int8).reshape(local_h, local_w)

        offset_x = int(round((local_origin_x - self.origin_x) / self.resolution))
        offset_y = int(round((local_origin_y - self.origin_y) / self.resolution))

        l_x_start, l_x_end = 0, local_w
        l_y_start, l_y_end = 0, local_h
        g_x_start = offset_x
        g_x_end = offset_x + local_w
        g_y_start = offset_y
        g_y_end = offset_y + local_h

        if g_x_start < 0:
            l_x_start -= g_x_start; g_x_start = 0
        if g_y_start < 0:
            l_y_start -= g_y_start; g_y_start = 0
        if g_x_end > self.width:
            over = g_x_end - self.width; g_x_end = self.width; l_x_end -= over
        if g_y_end > self.height:
            over = g_y_end - self.height; g_y_end = self.height; l_y_end -= over

        if l_x_start >= l_x_end or l_y_start >= l_y_end:
            return

        local_patch = local_data[l_y_start:l_y_end, l_x_start:l_x_end]
        global_patch = self.global_grid[g_y_start:g_y_end, g_x_start:g_x_end]

        # 融合占据 (100)
        obstacle_mask = (local_patch == 100)
        global_patch[obstacle_mask] = 100

    def update_and_publish(self):
        # 1. 计算全局 ESDF
        self.global_esdf = self._chamfer_distance_2d(self.global_grid, self.resolution)

        # 2. 发布占据图
        self.publish_occupancy_grid()

        # 3. 发布 ESDF 点云 (采样发布，防止点太多卡顿)
        self.publish_esdf_cloud()

    def publish_occupancy_grid(self):
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.info.resolution = self.resolution
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        data = self.global_grid.astype(np.int8)
        msg.data = data.reshape(-1).tolist()
        self.pub_map.publish(msg)

    def publish_esdf_cloud(self):
        # 降采样发布 (每隔2个点发一个)，否则全图点云太大
        stride = 2
        ys = np.arange(0, self.height, stride, dtype=np.int32)
        xs = np.arange(0, self.width, stride, dtype=np.int32)
        yy, xx = np.meshgrid(ys, xs, indexing='ij')

        d = self.global_esdf[yy, xx]
        occ = self.global_grid[yy, xx]
        
        # 只显示非占据且距离小于 3米的区域 (太远的安全区没必要显示)
        mask = (occ == 0) & np.isfinite(d) & (d < 3.0)
        
        if not np.any(mask):
            return

        wx = self.origin_x + (xx[mask].astype(np.float32) + 0.5) * self.resolution
        wy = self.origin_y + (yy[mask].astype(np.float32) + 0.5) * self.resolution
        # 把 ESDF 显示在地面 z=-0.5，不遮挡飞机
        wz = np.full_like(wx, -0.5, dtype=np.float32)

        # Intensity = 距离
        intensity = d[mask].astype(np.float32)

        pts = np.stack([wx, wy, wz, intensity], axis=1).astype(np.float32)

        msg = PointCloud2()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.height = 1
        msg.width = pts.shape[0]
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = 16 * msg.width
        msg.is_dense = True
        msg.data = pts.tobytes()
        self.pub_esdf.publish(msg)

    def _chamfer_distance_2d(self, occ: np.ndarray, res: float) -> np.ndarray:
        h, w = occ.shape
        inf = 1e9
        dist = np.full((h, w), inf, dtype=np.float32)
        dist[occ == 100] = 0.0 # 障碍物距离为0

        # forward
        for y in range(h):
            for x in range(w):
                d = dist[y, x]
                if d == 0.0: continue
                if x > 0: d = min(d, dist[y, x - 1] + 1.0)
                if y > 0: d = min(d, dist[y - 1, x] + 1.0)
                if x > 0 and y > 0: d = min(d, dist[y - 1, x - 1] + 1.4142)
                if x + 1 < w and y > 0: d = min(d, dist[y - 1, x + 1] + 1.4142)
                dist[y, x] = d

        # backward
        for y in range(h - 1, -1, -1):
            for x in range(w - 1, -1, -1):
                d = dist[y, x]
                if d == 0.0: continue
                if x + 1 < w: d = min(d, dist[y, x + 1] + 1.0)
                if y + 1 < h: d = min(d, dist[y + 1, x] + 1.0)
                if x + 1 < w and y + 1 < h: d = min(d, dist[y + 1, x + 1] + 1.4142)
                if x > 0 and y + 1 < h: d = min(d, dist[y + 1, x - 1] + 1.4142)
                dist[y, x] = d

        dist_m = dist * res
        return dist_m.astype(np.float32)

    def handle_save(self, request, response):
        try:
            save_dir = self.get_parameter('save_dir').get_parameter_value().string_value
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # --- 1. 保存黑白地图 (JPG) ---
            img_data = np.zeros_like(self.global_grid, dtype=np.uint8)
            img_data[self.global_grid == 0] = 255
            img_data[self.global_grid == 100] = 0
            img_data = np.flipud(img_data) # 翻转以匹配图片坐标
            
            image = Image.fromarray(img_data)
            new_size = (self.width * self.scale_factor, self.height * self.scale_factor)
            image = image.resize(new_size, resample=Image.NEAREST)
            
            map_path = os.path.join(save_dir, f"map_{timestamp}.jpg")
            image.save(map_path, quality=95)

            # --- 2. 保存 ESDF 热力图 (PNG) ---
            # 将距离映射到 0-255 用于显示 (假设最大显示距离 5m)
            esdf_vis = self.global_esdf.copy()
            esdf_vis = np.flipud(esdf_vis) # 同样翻转
            max_dist = 5.0
            esdf_norm = np.clip(esdf_vis / max_dist, 0.0, 1.0) * 255.0
            esdf_img = Image.fromarray(esdf_norm.astype(np.uint8))
            # 放大
            esdf_img = esdf_img.resize(new_size, resample=Image.NEAREST)
            
            esdf_img_path = os.path.join(save_dir, f"esdf_viz_{timestamp}.png")
            esdf_img.save(esdf_img_path)

            # --- 3. 保存 ESDF 原始数据 (NPY) ---
            # 这是给算法用的，包含精确浮点数距离
            # 注意：保存的是未翻转的原始矩阵，符合栅格地图坐标系
            npy_path = os.path.join(save_dir, f"esdf_data_{timestamp}.npy")
            np.save(npy_path, self.global_esdf)
            
            response.success = True
            response.message = f"Saved: JPG, PNG(ESDF), NPY to {save_dir}"
            self.get_logger().info(f"地图与ESDF数据已保存到: {save_dir}")
            
        except Exception as e:
            response.success = False
            response.message = str(e)
            self.get_logger().error(f"保存失败: {e}")
            
        return response

def main(args=None):
    rclpy.init(args=args)
    node = GlobalMapper()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()