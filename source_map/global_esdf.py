#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import OccupancyGrid, MapMetaData
from std_msgs.msg import Header
from example_interfaces.srv import Trigger


class UGVESDF(Node):
    def __init__(self):
        super().__init__('global_esdf')

        self.frame_id = 'map'
        self.map_size_x = 40.0
        self.map_size_y = 40.0
        self.resolution = 0.20

        self.slice_z_center = 1.0   # 抬高到 0.5m
        self.slice_z_half_thickness = 0.3 # 0.3m的切片厚度

        self.near_dist_thresh = 2.0
        self.near_sample_stride = 1

        self.width = int(self.map_size_x / self.resolution)
        self.height = int(self.map_size_y / self.resolution)
        self.origin_x = -self.map_size_x / 2.0
        self.origin_y = -self.map_size_y / 2.0

        self.map_points = None
        self.occ = None
        self.esdf = None

        # 输出缓存（定时重复发布）
        self._occ_msg = None
        self._near_msg = None

        self.sub = self.create_subscription(PointCloud2, '/global_map_raw', self.map_cb, 10)
        self.occ_pub = self.create_publisher(OccupancyGrid, '/esdf/occ_grid', 1)
        self.near_pub = self.create_publisher(PointCloud2, '/esdf/near_cloud', 1)
        self.query_srv = self.create_service(Trigger, '/esdf/query', self.handle_query)

        # 定时发布（哪怕只算一次，也要持续发，防止 RViz/节点后启动错过）
        self.pub_timer = self.create_timer(1.0, self.publish_cached)

        self.get_logger().info('global_esdf: waiting for /global_map_raw ...')

    def map_cb(self, msg: PointCloud2):
        if self.map_points is not None:
            return

        arr = np.frombuffer(msg.data, dtype=np.float32)
        if arr.size % 3 != 0:
            self.get_logger().error('global_esdf: invalid PointCloud2 data length')
            return

        self.map_points = arr.reshape((-1, 3)).copy()
        self.get_logger().info(f'global_esdf: got map points: {self.map_points.shape[0]}')

        self.build_esdf()
        self._occ_msg = self.build_occ_grid_msg()
        self._near_msg = self.build_near_cloud_msg()

        self.get_logger().info('global_esdf: ESDF built, will publish /esdf/occ_grid and /esdf/near_cloud at 1Hz.')

    def build_esdf(self):
        z = self.map_points[:, 2]
        mask_z = np.abs(z - self.slice_z_center) < self.slice_z_half_thickness
        pts = self.map_points[mask_z]
        if pts.shape[0] == 0:
            self.get_logger().error('global_esdf: no points in z-slice, check slice parameters')
            self.occ = np.zeros((self.height, self.width), dtype=np.uint8)
            self.esdf = np.full((self.height, self.width), np.inf, dtype=np.float32)
            return

        ix = ((pts[:, 0] - self.origin_x) / self.resolution).astype(np.int32)
        iy = ((pts[:, 1] - self.origin_y) / self.resolution).astype(np.int32)

        valid = (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        ix = ix[valid]
        iy = iy[valid]

        occ = np.zeros((self.height, self.width), dtype=np.uint8)
        occ[iy, ix] = 1
        self.occ = occ

        self.esdf = self.chamfer_distance_2d(occ, self.resolution)

    def chamfer_distance_2d(self, occ: np.ndarray, res: float) -> np.ndarray:
        h, w = occ.shape
        inf = 1e9
        dist = np.full((h, w), inf, dtype=np.float32)
        dist[occ > 0] = 0.0

        for y in range(h):
            for x in range(w):
                d = dist[y, x]
                if d == 0.0:
                    continue
                if x > 0:
                    d = min(d, dist[y, x - 1] + 1.0)
                if y > 0:
                    d = min(d, dist[y - 1, x] + 1.0)
                if x > 0 and y > 0:
                    d = min(d, dist[y - 1, x - 1] + 1.4142)
                if x + 1 < w and y > 0:
                    d = min(d, dist[y - 1, x + 1] + 1.4142)
                dist[y, x] = d

        for y in range(h - 1, -1, -1):
            for x in range(w - 1, -1, -1):
                d = dist[y, x]
                if d == 0.0:
                    continue
                if x + 1 < w:
                    d = min(d, dist[y, x + 1] + 1.0)
                if y + 1 < h:
                    d = min(d, dist[y + 1, x] + 1.0)
                if x + 1 < w and y + 1 < h:
                    d = min(d, dist[y + 1, x + 1] + 1.4142)
                if x > 0 and y + 1 < h:
                    d = min(d, dist[y + 1, x - 1] + 1.4142)
                dist[y, x] = d

        dist_m = dist * res
        dist_m[dist_m > 1e8] = np.inf
        return dist_m.astype(np.float32)

    def build_occ_grid_msg(self) -> OccupancyGrid:
        grid = OccupancyGrid()
        grid.header = Header()
        grid.header.frame_id = self.frame_id

        info = MapMetaData()
        info.resolution = float(self.resolution)
        info.width = self.width
        info.height = self.height
        info.origin.position.x = float(self.origin_x)
        info.origin.position.y = float(self.origin_y)
        info.origin.position.z = 0.0
        info.origin.orientation.w = 1.0
        grid.info = info

        data = np.zeros((self.height, self.width), dtype=np.int8)
        data[self.occ > 0] = 100
        grid.data = data.reshape(-1).tolist()
        return grid

    def build_near_cloud_msg(self) -> PointCloud2:
        # 选取 near 区域，发布 x,y,z,intensity
        ys = np.arange(0, self.height, self.near_sample_stride, dtype=np.int32)
        xs = np.arange(0, self.width, self.near_sample_stride, dtype=np.int32)
        yy, xx = np.meshgrid(ys, xs, indexing='ij')

        d = self.esdf[yy, xx]
        occ = self.occ[yy, xx]
        mask = (occ == 0) & np.isfinite(d) & (d < self.near_dist_thresh)

        wx = self.origin_x + (xx[mask].astype(np.float32) + 0.5) * self.resolution
        wy = self.origin_y + (yy[mask].astype(np.float32) + 0.5) * self.resolution
        wz = np.zeros_like(wx, dtype=np.float32)

        intensity = (self.near_dist_thresh - d[mask].astype(np.float32))

        pts = np.stack([wx, wy, wz, intensity], axis=1).astype(np.float32)

        msg = PointCloud2()
        msg.header = Header()
        msg.header.frame_id = self.frame_id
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
        return msg

    def publish_cached(self):
        if self._occ_msg is None or self._near_msg is None:
            return

        stamp = self.get_clock().now().to_msg()

        self._occ_msg.header.stamp = stamp
        self.occ_pub.publish(self._occ_msg)

        self._near_msg.header.stamp = stamp
        self.near_pub.publish(self._near_msg)

    def handle_query(self, request, response):
        if self.esdf is None:
            response.success = False
            response.message = "ESDF not ready"
            return response

        qx = float(self.get_parameter_or('query_x', 0.0).value)
        qy = float(self.get_parameter_or('query_y', 0.0).value)

        ix = int((qx - self.origin_x) / self.resolution)
        iy = int((qy - self.origin_y) / self.resolution)

        if ix < 0 or ix >= self.width or iy < 0 or iy >= self.height:
            response.success = False
            response.message = "out of map bounds"
            return response

        d = float(self.esdf[iy, ix])
        response.success = True
        response.message = f"distance={d:.3f} m"
        return response


def main(args=None):
    rclpy.init(args=args)
    node = UGVESDF()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()