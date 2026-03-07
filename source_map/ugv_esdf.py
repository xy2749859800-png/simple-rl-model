#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from nav_msgs.msg import OccupancyGrid, MapMetaData
from std_msgs.msg import Header
from example_interfaces.srv import Trigger

from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import TransformStamped


class UGVESDF(Node):
    """
    Strict LiDAR-consistent local ESDF (2D/2.5D):
    - Ray-traces LaserScan:
        free along ray, occupied at hit, unknown beyond hit
    - 6m hard max range, strict disk cropping
    - unknown_mode = 2:
        occ_grid publishes unknown as free (0)
        near_cloud only visualizes observed area (what LiDAR actually covered)
    - Optimized:
        ESDF recompute at 5Hz (0.2s), scan integration can be higher
        TF lookup robust (can_transform + try/except)
    """

    def __init__(self):
        super().__init__('ugv_esdf')

        # Frames
        self.fixed_frame = 'map'
        self.lidar_frame = 'car_lidar_link'

        # LiDAR range (strict)
        self.range_hard_max = 6.0
        self.range_min = 0.05
        self.range_max = 6.0  # runtime min(scan.range_max, hard_max)

        # Local window = bounding box of 6m disk
        self.window_size_x = 2.0 * self.range_hard_max
        self.window_size_y = 2.0 * self.range_hard_max
        self.resolution = 0.30  # 0.30m/cell (your setting)

        self.width = int(self.window_size_x / self.resolution)
        self.height = int(self.window_size_y / self.resolution)

        # ESDF visualization band
        self.near_dist_thresh = 2.0
        self.near_sample_stride = 1

        # Occupancy integration
        self.occ_decay = 0.98
        self.hit_value = 1.0
        self.occ_threshold = 0.5

        # unknown handling: 2 => unknown treated as free for planning
        self.unknown_mode = 2

        # Pose in map
        self.lidar_wx = 0.0
        self.lidar_wy = 0.0
        self.lidar_yaw = 0.0

        # Grid origin in map (updated each scan)
        self.origin_x = 0.0
        self.origin_y = 0.0

        # Internal grids
        self.occ_float = np.zeros((self.height, self.width), dtype=np.float32)
        self.occ = np.zeros((self.height, self.width), dtype=np.uint8)

        self.observed_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        self.free_mask = np.zeros((self.height, self.width), dtype=np.uint8)

        self.esdf = np.full((self.height, self.width), np.inf, dtype=np.float32)

        # Cached outputs
        self._occ_msg = None
        self._near_msg = None

        # Dirty flag: scan updated occupancy, ESDF should be recomputed at next tick
        self._dirty = False

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # I/O
        self.occ_pub = self.create_publisher(OccupancyGrid, '/ugv_esdf/occ_grid', 1)
        self.near_pub = self.create_publisher(PointCloud2, '/ugv_esdf/near_cloud', 1)
        self.query_srv = self.create_service(Trigger, '/ugv_esdf/query', self.handle_query)

        # Publish cached outputs at 1Hz (RViz won't miss)
        self.pub_timer = self.create_timer(1.0, self.publish_cached)

        # ESDF recompute timer (5Hz)
        self.esdf_period = 0.2
        self.esdf_timer = self.create_timer(self.esdf_period, self.esdf_timer_cb)

        # Subscribe /car/scan only after TF is ready
        self.sub_scan = None
        self.tf_wait_timer = self.create_timer(0.2, self.wait_tf_then_subscribe)

        self.get_logger().info('ugv_esdf: waiting TF map <- car_lidar_link ... (will subscribe /car/scan after ready)')

    def wait_tf_then_subscribe(self):
        try:
            ok = self.tf_buffer.can_transform(
                self.fixed_frame,
                self.lidar_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.1)
            )
        except Exception:
            ok = False

        if not ok:
            return

        if self.sub_scan is None:
            self.sub_scan = self.create_subscription(LaserScan, '/car/scan', self.scan_cb, 10)
            self.get_logger().info('ugv_esdf: TF ready. Subscribed to /car/scan.')
        self.tf_wait_timer.cancel()

    def scan_cb(self, msg: LaserScan):
        # Update range limits
        if msg.range_min > 0.0:
            self.range_min = float(msg.range_min)
        if msg.range_max > 0.0:
            self.range_max = min(float(msg.range_max), self.range_hard_max)
        else:
            self.range_max = self.range_hard_max

        # Robust TF lookup: check can_transform then lookup latest
        src_frame = msg.header.frame_id if msg.header.frame_id else self.lidar_frame
        try:
            if not self.tf_buffer.can_transform(
                self.fixed_frame, src_frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05)
            ):
                return
            tf: TransformStamped = self.tf_buffer.lookup_transform(
                self.fixed_frame,
                src_frame,
                rclpy.time.Time(),  # latest
                timeout=rclpy.duration.Duration(seconds=0.05)
            )
        except Exception:
            # TF jitter or cache not ready; skip this scan
            return

        # Update pose
        self.lidar_wx = tf.transform.translation.x
        self.lidar_wy = tf.transform.translation.y
        self.lidar_yaw = self._yaw_from_quat(tf.transform.rotation.x,
                                             tf.transform.rotation.y,
                                             tf.transform.rotation.z,
                                             tf.transform.rotation.w)

        # Window origin centered on lidar
        self.origin_x = self.lidar_wx - self.window_size_x / 2.0
        self.origin_y = self.lidar_wy - self.window_size_y / 2.0

        # Decay occupancy; reset masks for this scan
        self.occ_float *= self.occ_decay
        self.observed_mask.fill(0)
        self.free_mask.fill(0)

        # Ray-trace scan into grid (updates occ_float/observed/free)
        self._integrate_scan_rays(msg)

        # Mark dirty: ESDF will be recomputed in esdf_timer_cb (5Hz)
        self._dirty = True

    def esdf_timer_cb(self):
        # Recompute ESDF at low frequency
        if not self._dirty:
            return
        self._dirty = False

        self.occ = (self.occ_float > self.occ_threshold).astype(np.uint8)
        self.esdf = self._chamfer_distance_2d(self.occ, self.resolution)

        self._occ_msg = self._build_occ_grid_msg()
        self._near_msg = self._build_near_cloud_msg()

    def _integrate_scan_rays(self, msg: LaserScan):
        # Lidar position in grid coords
        sx = int((self.lidar_wx - self.origin_x) / self.resolution)
        sy = int((self.lidar_wy - self.origin_y) / self.resolution)
        if not (0 <= sx < self.width and 0 <= sy < self.height):
            return

        angles = msg.angle_min + np.arange(len(msg.ranges), dtype=np.float32) * msg.angle_increment
        ranges = np.array(msg.ranges, dtype=np.float32)

        cy = math.cos(self.lidar_yaw)
        syaw = math.sin(self.lidar_yaw)

        for a, r in zip(angles, ranges):
            if not np.isfinite(r):
                r_use = self.range_max
                hit = False
            else:
                r_use = float(r)
                if r_use < self.range_min:
                    continue
                if r_use > self.range_max:
                    r_use = self.range_max
                    hit = False
                else:
                    hit = True

            # Endpoint in lidar frame
            ex_l = r_use * math.cos(float(a))
            ey_l = r_use * math.sin(float(a))

            # Endpoint in map
            ex_m = self.lidar_wx + ex_l * cy - ey_l * syaw
            ey_m = self.lidar_wy + ex_l * syaw + ey_l * cy

            # Endpoint in grid
            ex = int((ex_m - self.origin_x) / self.resolution)
            ey = int((ey_m - self.origin_y) / self.resolution)

            cells = self._bresenham(sx, sy, ex, ey)
            if not cells:
                continue

            if hit:
                free_cells = cells[:-1]
                hit_cell = cells[-1]
            else:
                free_cells = cells
                hit_cell = None

            for cx_, cy_ in free_cells:
                if 0 <= cx_ < self.width and 0 <= cy_ < self.height:
                    self.observed_mask[cy_, cx_] = 1
                    self.free_mask[cy_, cx_] = 1

            if hit_cell is not None:
                hx, hy = hit_cell
                if 0 <= hx < self.width and 0 <= hy < self.height:
                    self.observed_mask[hy, hx] = 1
                    self.occ_float[hy, hx] = max(self.occ_float[hy, hx], self.hit_value)

    @staticmethod
    def _bresenham(x0, y0, x1, y1):
        cells = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        if dx == 0 and dy == 0:
            return [(x0, y0)]

        if dx >= dy:
            err = dx / 2.0
            while x != x1:
                cells.append((x, y))
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
            cells.append((x1, y1))
        else:
            err = dy / 2.0
            while y != y1:
                cells.append((x, y))
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy
            cells.append((x1, y1))

        return cells

    def publish_cached(self):
        if self._occ_msg is None or self._near_msg is None:
            return
        stamp = self.get_clock().now().to_msg()
        self._occ_msg.header.stamp = stamp
        self.occ_pub.publish(self._occ_msg)
        self._near_msg.header.stamp = stamp
        self.near_pub.publish(self._near_msg)

    def _build_occ_grid_msg(self) -> OccupancyGrid:
        grid = OccupancyGrid()
        grid.header = Header()
        grid.header.frame_id = self.fixed_frame

        info = MapMetaData()
        info.resolution = float(self.resolution)
        info.width = self.width
        info.height = self.height
        info.origin.position.x = float(self.origin_x)
        info.origin.position.y = float(self.origin_y)
        info.origin.position.z = 0.0
        info.origin.orientation.w = 1.0
        grid.info = info

        if self.unknown_mode == 2:
            # unknown treated as free
            data = np.zeros((self.height, self.width), dtype=np.int8)
            data[(self.observed_mask > 0) & (self.occ > 0)] = 100
        else:
            data = np.full((self.height, self.width), -1, dtype=np.int8)
            obs = self.observed_mask > 0
            data[obs] = 0
            data[obs & (self.occ > 0)] = 100

        grid.data = data.reshape(-1).tolist()
        return grid

    def _build_near_cloud_msg(self) -> PointCloud2:
        ys = np.arange(0, self.height, self.near_sample_stride, dtype=np.int32)
        xs = np.arange(0, self.width, self.near_sample_stride, dtype=np.int32)
        yy, xx = np.meshgrid(ys, xs, indexing='ij')

        d = self.esdf[yy, xx]
        occ = self.occ[yy, xx]
        obs = self.observed_mask[yy, xx]

        mask = (occ == 0) & (obs > 0) & np.isfinite(d) & (d < self.near_dist_thresh)
        if not np.any(mask):
            pts = np.zeros((0, 4), dtype=np.float32)
        else:
            wx = self.origin_x + (xx[mask].astype(np.float32) + 0.5) * self.resolution
            wy = self.origin_y + (yy[mask].astype(np.float32) + 0.5) * self.resolution
            wz = np.zeros_like(wx, dtype=np.float32)

            dx = wx - self.lidar_wx
            dy = wy - self.lidar_wy
            mask_r = (dx * dx + dy * dy) <= (self.range_max * self.range_max)

            wx = wx[mask_r]
            wy = wy[mask_r]
            wz = wz[mask_r]

            dd = d[yy[mask], xx[mask]].astype(np.float32)[mask_r]
            intensity = (self.near_dist_thresh - dd).astype(np.float32)

            pts = np.stack([wx, wy, wz, intensity], axis=1).astype(np.float32)

        msg = PointCloud2()
        msg.header = Header()
        msg.header.frame_id = self.fixed_frame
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

    def _chamfer_distance_2d(self, occ: np.ndarray, res: float) -> np.ndarray:
        h, w = occ.shape
        inf = 1e9
        dist = np.full((h, w), inf, dtype=np.float32)
        dist[occ > 0] = 0.0

        # forward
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

        # backward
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
            response.message = "out of local map bounds"
            return response

        d = float(self.esdf[iy, ix])
        response.success = True
        response.message = f"distance={d:.3f} m"
        return response

    @staticmethod
    def _yaw_from_quat(x, y, z, w) -> float:
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)


def main(args=None):
    rclpy.init(args=args)
    node = UGVESDF()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()