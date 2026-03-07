
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os

# ==========================================
# 1. Force add the test_model path so Python can find model_planner.py
#    This directory contains model_planner.py, esdf_map.py, astar.py etc.
# ==========================================
MODEL_DIR = "/home/ubuntu2204/ws/src/simple_sim/test_model"

if MODEL_DIR not in sys.path:
    sys.path.append(MODEL_DIR)

# --- 关键修改：强制检查依赖 ---
# 在导入 model_planner 之前，先检查 onnxruntime 是否存在。
# 如果不存在，直接报错并退出，避免后续产生误导性的成功日志。
try:
    import onnxruntime
except ImportError as e:
    print(f"\n[CRITICAL ERROR] Failed to import 'onnxruntime'.")
    print(f"Current Python executable: {sys.executable}")
    print(f"Please activate your virtual environment before running this node:")
    print(f"  source ~/myenv/bin/activate")
    print(f"If you have already activated it, ensure onnxruntime is installed:")
    print(f"  pip install onnxruntime\n")
    sys.exit(1) # 直接退出

# Try importing model_planner
try:
    from model_planner import ModelPlanner
except ImportError as e:
    print(f"[Error] Failed to import 'model_planner' from {MODEL_DIR}")
    print(f"Details: {e}")
    sys.exit(1)

import rclpy
from rclpy.node import Node
import math
import numpy as np
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Path
from tf2_ros import Buffer, TransformListener

class UGVController(Node):
    def __init__(self):
        super().__init__('ugv_controller')
        # Subscribe to external path input (optional, if you have another planner)
        self.sub_path = self.create_subscription(Path, '/ugv/path', self.path_cb, 10)
        # Subscribe to RViz Goal
        self.sub_goal = self.create_subscription(PoseStamped, '/goal_pose', self.goal_cb, 10)
        
        # Publisher for control commands
        self.pub_cmd = self.create_publisher(Twist, '/car/cmd_vel', 10)
        
        # Publisher for the planned path (for visualization in RViz)
        self.pub_planned_path = self.create_publisher(Path, '/ugv/planned_path', 10)

        # TF listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Load the Model Planner
        # We use the absolute path to the onnx file located in MODEL_DIR
        onnx_path = os.path.join(MODEL_DIR, "path_model.onnx")
        self.get_logger().info(f"Loading model from: {onnx_path}")
        
        try:
            self.planner = ModelPlanner(model_path=onnx_path)
            self.get_logger().info("Model loaded successfully!")
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            # Explicitly raise exception to crash the node if model loading fails
            raise e

        # Pure Pursuit Controller Parameters
        self.lookahead_dist = 1.0  # Lookahead distance (meters)
        self.target_speed = 1.0    # Linear speed (m/s)
        self.k_p = 2.0             # Steering gain

        self.current_path = []  # Stores list of (x, y) tuples
        self.is_tracking = False

        # Control loop at 20Hz
        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info('UGV Trajectory Tracking Controller Started! Waiting for Goal...')

    def path_cb(self, msg):
        """Callback for receiving a path from an external source (like /ugv/path)"""
        self.current_path = []
        for p in msg.poses:
            self.current_path.append((p.pose.position.x, p.pose.position.y))
        
        if len(self.current_path) > 0:
            self.is_tracking = True
            self.get_logger().info(f'Received new path, length: {len(self.current_path)}, starting tracking!')

    def goal_cb(self, msg):
        """Callback for RViz 2D Goal Pose"""
        # 1. Get current robot position from TF
        try:
            tf = self.tf_buffer.lookup_transform('map', 'car_base_link', rclpy.time.Time())
            start_xy = (tf.transform.translation.x, tf.transform.translation.y)
        except Exception as exc:
            self.get_logger().warning(f'planner: tf not ready: {exc}')
            return

        # 2. Get goal position
        goal_xy = (msg.pose.position.x, msg.pose.position.y)
        self.get_logger().info(f"Planning from {start_xy} to {goal_xy} ...")

        # 3. Call the Model Planner
        try:
            # plan_world returns a list of (x, y) tuples in world coordinates
            path = self.planner.plan_world(start_xy, goal_xy)
            self.current_path = list(path)
            
            if self.current_path:
                self.is_tracking = True
                self.get_logger().info(f'Planner success! Path length: {len(self.current_path)}')
                
                # --- Publish Path for Visualization in RViz ---
                path_msg = Path()
                path_msg.header.frame_id = 'map'
                path_msg.header.stamp = self.get_clock().now().to_msg()
                
                for pt in self.current_path:
                    pose = PoseStamped()
                    pose.header.frame_id = 'map'
                    pose.pose.position.x = pt[0]
                    pose.pose.position.y = pt[1]
                    pose.pose.position.z = 0.0 # Assuming ground vehicle
                    path_msg.poses.append(pose)
                
                self.pub_planned_path.publish(path_msg)
                # ---------------------------------------------
            else:
                self.get_logger().warning("Planner returned empty path.")

        except Exception as exc:
            self.get_logger().error(f'Planner failed: {exc}')
            return

    def control_loop(self):
        """Pure Pursuit Control Loop"""
        if not self.is_tracking or not self.current_path:
            return

        # 1. Get current robot pose
        try:
            tf = self.tf_buffer.lookup_transform('map', 'car_base_link', rclpy.time.Time())
            car_x = tf.transform.translation.x
            car_y = tf.transform.translation.y
            # Calculate Yaw from Quaternion
            q = tf.transform.rotation
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            car_yaw = math.atan2(siny_cosp, cosy_cosp)
        except Exception:
            return

        # 2. Find Lookahead Point
        target_point = None
        closest_dist = float('inf')
        closest_idx = -1

        # Find the closest point on the path to the vehicle
        for i, (px, py) in enumerate(self.current_path):
            d = math.hypot(px - car_x, py - car_y)
            if d < closest_dist:
                closest_dist = d
                closest_idx = i

        # Look forward from the closest point to find the first point beyond lookahead_dist
        for i in range(closest_idx, len(self.current_path)):
            px, py = self.current_path[i]
            d = math.hypot(px - car_x, py - car_y)
            if d > self.lookahead_dist:
                target_point = (px, py)
                break
        
        # If no point found (end of path), use the last point
        if target_point is None:
            target_point = self.current_path[-1]
            dist_to_end = math.hypot(target_point[0] - car_x, target_point[1] - car_y)
            # Stop if close enough to goal
            if dist_to_end < 0.2:
                self.stop_car()
                self.is_tracking = False
                self.get_logger().info('Reached Goal!')
                return

        # 3. Calculate Control Commands
        tx, ty = target_point
        # Angle to target in world frame
        angle_to_target = math.atan2(ty - car_y, tx - car_x)
        # Steering error (alpha) in body frame
        alpha = angle_to_target - car_yaw

        # Normalize angle to [-pi, pi]
        while alpha > math.pi:
            alpha -= 2 * math.pi
        while alpha < -math.pi:
            alpha += 2 * math.pi

        # Proportional controller for steering
        ang_vel = alpha * self.k_p
        
        # Limit angular velocity
        ang_vel = max(-2.0, min(2.0, ang_vel))

        # 4. Publish Command
        cmd = Twist()
        cmd.linear.x = self.target_speed
        cmd.angular.z = ang_vel
        self.pub_cmd.publish(cmd)

    def stop_car(self):
        """Stop the vehicle"""
        cmd = Twist()
        self.pub_cmd.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = UGVController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()