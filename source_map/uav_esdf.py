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

from tf2_ros import Buffer, TransformListener


def quat_to_rotmat(x, y, z, w):
    """Quaternion (x,y,z,w) -> 3x3 rotation matrix."""
    xx = x * x
    yy = y * y
    zz = z * z
    ww = w * w

    xy = x * y
    xz = x * z
    yz = y * z
    xw = x * w
    yw = y * w
    zw = z * w

    return np.array([
        [ww + xx - yy - zz, 2.0 * (xy - zw),     2.0 * (xz + yw)],
        [2.0 * (xy + zw),     ww - xx + yy - zz, 2.0 * (yz - xw)],
        [2.0 * (xz - yw),     2.0 * (yz + xw),   ww - xx - yy + zz],
    ], dtype=np.float32)


class UAVESDF(Node):
    """
    Local 2D ESDF from DOWNWARD depth pointcloud.
    ** EgoPlanner Alignment **:
    - Uses a Rolling Window (Sliding Map) logic.
    - Memories obstacles until they move out of window.
    - Shifts grid as UAV moves.
    """

    def __init__(self):
        super().__init__('uav_esdf')

        # Frames & topic
        self.fixed_frame = 'map'
        self.camera_frame = 'camera_down_link'
        self.cloud_topic = '/uav/camera_down/depth/points'

        # Local window (meters)
        self.window_size_x = 12.0
        self.window_size_y = 12.0
        self.resolution = 0.20

        self.width = int(self.window_size_x / self.resolution)
        self.height = int(self.window_size_y / self.resolution)

        # Occupancy integration
        # Log-odds style simple approach:
        # hit adds value, decay slowly removes dynamic obstacles
        self.occ_decay = 0.95  # Slower decay to keep memory (0.0=instant forget, 1.0=never forget)
        self.hit_value = 1.0
        self.occ_threshold = 0.5

        # ESDF visualization band
        self.near_dist_thresh = 2.0
        self.near_sample_stride = 1

        # Dilate observed mask so ESDF band is visible (cells)
        self.obs_dilate_cells = 3

        # Optional map-frame z filtering
        self.z_min = -0.5
        self.z_max = 4.5

        # Pose (camera in map)
        self.cam_tx = 0.0
        self.cam_ty = 0.0
        self.cam_tz = 0.0

        # Grid origin in map (anchored to resolution grid)
        self.origin_x = 0.0
        self.origin_y = 0.0

        # Internal grids (Persistent Memory)
        self.occ_float = np.zeros((self.height, self.width), dtype=np.float32)
        self.occ = np.zeros((self.height, self.width), dtype=np.uint8)
        self.esdf = np.full((self.height, self.width), np.inf, dtype=np.float32)
        self.observed_mask = np.zeros((self.height, self.width), dtype=np.uint8)

        # Cached outputs
        self._occ_msg = None
        self._near_msg = None

        # Dirty flag for ESDF recompute
        self._dirty = False

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publishers
        self.occ_pub = self.create_publisher(OccupancyGrid, '/uav_esdf/occ_grid', 1)
        self.near_pub = self.create_publisher(PointCloud2, '/uav_esdf/near_cloud', 1)
        self.query_srv = self.create_service(Trigger, '/uav_esdf/query', self.handle_query)

        # Publish cached outputs at 1Hz
        self.pub_timer = self.create_timer(1.0, self.publish_cached)

        # ESDF recompute at 5Hz
        self.esdf_timer = self.create_timer(0.2, self.esdf_timer_cb)

        # Subscribe after TF ready (Plan A)
        self.sub_cloud = None
        self.tf_wait_timer = self.create_timer(0.2, self.wait_tf_then_subscribe)

        self.get_logger().info('uav_esdf: waiting TF map <- camera_down_link ... (rolling map mode)')

    def wait_tf_then_subscribe(self):
        try:
            ok = self.tf_buffer.can_transform(
                self.fixed_frame,
                self.camera_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.1)
            )
        except Exception:
            ok = False

        if not ok:
            return

        if self.sub_cloud is None:
            self.sub_cloud = self.create_subscription(PointCloud2, self.cloud_topic, self.cloud_cb, 10)
            self.get_logger().info(f'uav_esdf: TF ready. Subscribed to {self.cloud_topic}')
            
            # Init origin based on first TF
            try:
                tf = self.tf_buffer.lookup_transform(self.fixed_frame, self.camera_frame, rclpy.time.Time())
                tx = tf.transform.translation.x
                ty = tf.transform.translation.y
                # Snap origin to grid resolution
                self.origin_x = round((tx - self.window_size_x/2) / self.resolution) * self.resolution
                self.origin_y = round((ty - self.window_size_y/2) / self.resolution) * self.resolution
            except:
                pass
                
        self.tf_wait_timer.cancel()

    def cloud_cb(self, msg: PointCloud2):
        src_frame = msg.header.frame_id if msg.header.frame_id else self.camera_frame

        try:
            if not self.tf_buffer.can_transform(
                self.fixed_frame, src_frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05)
            ):
                return

            tf = self.tf_buffer.lookup_transform(
                self.fixed_frame, src_frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05)
            )
        except Exception:
            return

        self.cam_tx = float(tf.transform.translation.x)
        self.cam_ty = float(tf.transform.translation.y)
        self.cam_tz = float(tf.transform.translation.z)

        qx = float(tf.transform.rotation.x)
        qy = float(tf.transform.rotation.y)
        qz = float(tf.transform.rotation.z)
        qw = float(tf.transform.rotation.w)

        norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        if norm < 1e-6:
            return
        qx /= norm; qy /= norm; qz /= norm; qw /= norm

        R = quat_to_rotmat(qx, qy, qz, qw)

        # --- Sliding Window Logic (Rolling Map) ---
        # 1. Calculate desired origin (centered on camera, snapped to grid)
        desired_x = round((self.cam_tx - self.window_size_x/2) / self.resolution) * self.resolution
        desired_y = round((self.cam_ty - self.window_size_y/2) / self.resolution) * self.resolution

        # 2. Calculate shift in integer indices
        shift_x = int(round((desired_x - self.origin_x) / self.resolution))
        shift_y = int(round((desired_y - self.origin_y) / self.resolution))

        # 3. Shift grid if needed
        if shift_x != 0 or shift_y != 0:
            self._shift_map(shift_x, shift_y)
            self.origin_x += shift_x * self.resolution
            self.origin_y += shift_y * self.resolution

        # --- Update Occupancy ---
        # Decay (slowly forget old obstacles)
        self.occ_float *= self.occ_decay
        # Note: We do NOT clear observed_mask here to keep memory of "seen" areas

        pts_cam = self._parse_xyz(msg)
        if pts_cam is None or pts_cam.shape[0] == 0:
            self._dirty = True
            return

        # Transform to map
        pts_map = (pts_cam @ R.T) + np.array([self.cam_tx, self.cam_ty, self.cam_tz], dtype=np.float32)

        # Height filter
        if self.z_min is not None and self.z_max is not None:
            mz = pts_map[:, 2]
            m = (mz >= self.z_min) & (mz <= self.z_max)
            pts_map = pts_map[m]
            if pts_map.shape[0] == 0:
                self._dirty = True
                return

        # Project to XY
        ix = ((pts_map[:, 0] - self.origin_x) / self.resolution).astype(np.int32)
        iy = ((pts_map[:, 1] - self.origin_y) / self.resolution).astype(np.int32)

        inside = (ix >= 0) & (ix < self.width) & (iy >= 0) & (iy < self.height)
        ix = ix[inside]
        iy = iy[inside]

        if ix.size > 0:
            # Hit update: increase occupancy
            # Use max to prevent over-saturation per frame, but array keeps value
            np.add.at(self.occ_float, (iy, ix), 0.5) # Accumulate evidence
            # Clamp
            self.occ_float = np.clip(self.occ_float, 0.0, 5.0) # Max confidence cap
            
            # Mark as observed
            self.observed_mask[iy, ix] = 1

        self._dirty = True

    def _shift_map(self, sx, sy):
        """
        Scrolls the local map data to keep drone in center.
        New areas are initialized to 0 (unknown/free).
        """
        # Shift X
        if sx > 0:
            self.occ_float = np.roll(self.occ_float, -sx, axis=1)
            self.observed_mask = np.roll(self.observed_mask, -sx, axis=1)
            self.occ_float[:, -sx:] = 0
            self.observed_mask[:, -sx:] = 0
        elif sx < 0:
            self.occ_float = np.roll(self.occ_float, -sx, axis=1)
            self.observed_mask = np.roll(self.observed_mask, -sx, axis=1)
            self.occ_float[:, :-sx] = 0
            self.observed_mask[:, :-sx] = 0

        # Shift Y
        if sy > 0:
            self.occ_float = np.roll(self.occ_float, -sy, axis=0)
            self.observed_mask = np.roll(self.observed_mask, -sy, axis=0)
            self.occ_float[-sy:, :] = 0
            self.observed_mask[-sy:, :] = 0
        elif sy < 0:
            self.occ_float = np.roll(self.occ_float, -sy, axis=0)
            self.observed_mask = np.roll(self.observed_mask, -sy, axis=0)
            self.occ_float[:-sy, :] = 0
            self.observed_mask[:-sy, :] = 0

    def _parse_xyz(self, msg: PointCloud2):
        if msg.point_step == 12:
            arr = np.frombuffer(msg.data, dtype=np.float32)
            if arr.size % 3 != 0: return None
            pts = arr.reshape((-1, 3))
            mask = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 2])
            return pts[mask].astype(np.float32)
        step_f = msg.point_step // 4
        if step_f < 3: return None
        arr = np.frombuffer(msg.data, dtype=np.float32)
        pts = arr.reshape((-1, step_f))[:, 0:3]
        mask = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 2])
        return pts[mask].astype(np.float32)

    def esdf_timer_cb(self):
        if not self._dirty:
            return
        self._dirty = False

        self.occ = (self.occ_float > self.occ_threshold).astype(np.uint8)
        self.esdf = self._chamfer_distance_2d(self.occ, self.resolution)

        self._occ_msg = self._build_occ_grid_msg()
        self._near_msg = self._build_near_cloud_msg()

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
        grid.info.resolution = float(self.resolution)
        grid.info.width = self.width
        grid.info.height = self.height
        grid.info.origin.position.x = float(self.origin_x)
        grid.info.origin.position.y = float(self.origin_y)
        grid.info.origin.position.z = 0.0
        grid.info.origin.orientation.w = 1.0

        data = np.zeros((self.height, self.width), dtype=np.int8)
        data[self.occ > 0] = 100
        grid.data = data.reshape(-1).tolist()
        return grid

    def _build_near_cloud_msg(self) -> PointCloud2:
        obs_dil = self._dilate_mask(self.observed_mask, self.obs_dilate_cells)

        ys = np.arange(0, self.height, self.near_sample_stride, dtype=np.int32)
        xs = np.arange(0, self.width, self.near_sample_stride, dtype=np.int32)
        yy, xx = np.meshgrid(ys, xs, indexing='ij')

        d = self.esdf[yy, xx]
        occ = self.occ[yy, xx]
        obs = obs_dil[yy, xx]

        # Viz mask: free space + observed + near obstacle
        mask = (occ == 0) & (obs > 0) & np.isfinite(d) & (d < self.near_dist_thresh)

        if not np.any(mask):
            pts = np.zeros((0, 4), dtype=np.float32)
        else:
            wx = self.origin_x + (xx[mask].astype(np.float32) + 0.5) * self.resolution
            wy = self.origin_y + (yy[mask].astype(np.float32) + 0.5) * self.resolution
            wz = np.zeros_like(wx, dtype=np.float32)

            dd = d[yy[mask], xx[mask]].astype(np.float32)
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

    def _dilate_mask(self, mask: np.ndarray, r: int) -> np.ndarray:
        if r <= 0: return mask
        out = mask.copy()
        h, w = mask.shape
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx == 0 and dy == 0: continue
                shifted = np.zeros_like(mask)
                ys = slice(max(0, dy), h + min(0, dy))
                xs = slice(max(0, dx), w + min(0, dx))
                ys2 = slice(max(0, -dy), h - max(0, dy))
                xs2 = slice(max(0, -dx), w - max(0, dx))
                shifted[ys2, xs2] = mask[ys, xs]
                out = np.maximum(out, shifted)
        return out

    def _chamfer_distance_2d(self, occ: np.ndarray, res: float) -> np.ndarray:
        h, w = occ.shape
        inf = 1e9
        dist = np.full((h, w), inf, dtype=np.float32)
        dist[occ > 0] = 0.0
        for y in range(h):
            for x in range(w):
                d = dist[y, x]
                if d == 0.0: continue
                if x > 0: d = min(d, dist[y, x - 1] + 1.0)
                if y > 0: d = min(d, dist[y - 1, x] + 1.0)
                if x > 0 and y > 0: d = min(d, dist[y - 1, x - 1] + 1.4142)
                if x + 1 < w and y > 0: d = min(d, dist[y - 1, x + 1] + 1.4142)
                dist[y, x] = d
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


def main(args=None):
    rclpy.init(args=args)
    node = UAVESDF()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()