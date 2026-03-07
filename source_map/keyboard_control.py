#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

import sys
import select
import termios
import tty
import time

msg = """

多机器人万能遥控器
【无人机控制 (WASD + Q/E + X)】
- W：前进锁存（按一次保持前进）
- X：后退锁存（按一次保持后退）
- Q：上升（点按=上升一点；长按=持续上升）
- E：下降（点按=下降一点；长按=持续下降）
- A/D：左/右旋（点按短打；长按持续）
- S：悬停（清零所有 UAV 动作）

【无人车控制 (IJKL + O)】
- I：前进锁存
- K：后退锁存
- J/L：左/右转（点按短打；长按持续）
- O：停车（清零）

按 Ctrl+C 退出
---------------------------
"""

PUBLISH_HZ = 50.0

HOLD_TIMEOUT = 0.20
TAP_PULSE = 0.12

class UniversalTeleop(Node):
    def __init__(self):
        super().__init__('universal_teleop')
        self.pub_uav = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_ugv = self.create_publisher(Twist, '/car/cmd_vel', 10)

        self.uav_speed = 1.0
        self.uav_turn = 1.0
        self.ugv_speed = 0.5
        self.ugv_turn = 1.0

        # UAV：前后退锁存（-1/0/+1）；偏航/升降短打/长按实时计算
        self.uav_fwd_state = 0
        self.uav_yaw = 0.0
        self.uav_vz = 0.0

        # UGV：油门锁存；转向短打/长按实时计算
        self.ugv_throttle_state = 0
        self.ugv_yaw = 0.0

def read_all_keys():
    keys = []
    while True:
        rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not rlist:
            break
        ch = sys.stdin.read(1)
        if not ch:
            break
        keys.append(ch)
    return keys

def main(args=None):
    rclpy.init(args=args)
    node = UniversalTeleop()

    settings = termios.tcgetattr(sys.stdin)

    tty.setraw(sys.stdin.fileno())
    new = termios.tcgetattr(sys.stdin)
    new[3] = new[3] & ~(termios.ECHO | termios.ICANON)
    new[6][termios.VMIN] = 0
    new[6][termios.VTIME] = 0
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, new)

    # 需要短打/长按的键
    keys_pulse = ('a', 'd', 'q', 'e', 'j', 'l')
    last_seen = {k: 0.0 for k in keys_pulse}
    pulse_until = {k: 0.0 for k in keys_pulse}

    def held(ch: str, now: float) -> bool:
        return (now - last_seen.get(ch, 0.0)) <= HOLD_TIMEOUT

    def active(ch: str, now: float) -> bool:
        return held(ch, now) or (now < pulse_until.get(ch, 0.0))

    period = 1.0 / PUBLISH_HZ

    print(msg)
    try:
        while rclpy.ok():
            now = time.monotonic()

            for key in read_all_keys():
                if key == '\x03':
                    return

                # -------- UAV：前后退锁存 / 悬停清零 --------
                if key == 'w':
                    node.uav_fwd_state = +1
                elif key == 'x':
                    node.uav_fwd_state = -1
                elif key == 's':
                    node.uav_fwd_state = 0
                    node.uav_yaw = 0.0
                    node.uav_vz = 0.0
                    for k in ('a', 'd', 'q', 'e'):
                        last_seen[k] = 0.0
                        pulse_until[k] = 0.0

                # UAV：偏航+升降（短打/长按）
                if key in ('a', 'd', 'q', 'e'):
                    last_seen[key] = now
                    pulse_until[key] = max(pulse_until[key], now + TAP_PULSE)

                # -------- UGV：油门锁存 / 停车清零 --------
                if key == 'i':
                    node.ugv_throttle_state = +1
                elif key == 'k':
                    node.ugv_throttle_state = -1
                elif key == 'o':
                    node.ugv_throttle_state = 0
                    node.ugv_yaw = 0.0
                    for k in ('j', 'l'):
                        last_seen[k] = 0.0
                        pulse_until[k] = 0.0

                # UGV：转向（短打/长按）
                if key in ('j', 'l'):
                    last_seen[key] = now
                    pulse_until[key] = max(pulse_until[key], now + TAP_PULSE)

            # -------- UAV：偏航（可与前后退/升降组合）--------
            left_yaw = active('a', now)
            right_yaw = active('d', now)
            if left_yaw and not right_yaw:
                node.uav_yaw = node.uav_turn
            elif right_yaw and not left_yaw:
                node.uav_yaw = -node.uav_turn
            else:
                node.uav_yaw = 0.0

            # -------- UAV：升降（点按=动一下；长按=持续）--------
            up = active('q', now)
            down = active('e', now)
            if up and not down:
                node.uav_vz = node.uav_speed
            elif down and not up:
                node.uav_vz = -node.uav_speed
            else:
                node.uav_vz = 0.0

            uav_twist = Twist()
            uav_twist.linear.x = float(node.uav_fwd_state) * node.uav_speed
            uav_twist.linear.z = float(node.uav_vz)
            uav_twist.angular.z = float(node.uav_yaw)
            node.pub_uav.publish(uav_twist)

            # -------- UGV：转向（可与油门组合）--------
            left = active('j', now)
            right = active('l', now)
            if left and not right:
                node.ugv_yaw = node.ugv_turn
            elif right and not left:
                node.ugv_yaw = -node.ugv_turn
            else:
                node.ugv_yaw = 0.0

            ugv_twist = Twist()
            ugv_twist.linear.x = float(node.ugv_throttle_state) * node.ugv_speed
            ugv_twist.angular.z = float(node.ugv_yaw)
            node.pub_ugv.publish(ugv_twist)

            time.sleep(period)

    finally:
        stop = Twist()
        node.pub_uav.publish(stop)
        node.pub_ugv.publish(stop)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()