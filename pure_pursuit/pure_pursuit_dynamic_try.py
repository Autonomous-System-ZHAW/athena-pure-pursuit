#!/usr/bin/env python
import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import (
    PoseStamped,
    TwistStamped,
    Point,
    PoseWithCovarianceStamped,
    PointStamped,
)
from custom_msgs_pkg.msg import PathPoint
from custom_msgs_pkg.srv import SetWaypoints
from scipy.spatial.transform import Rotation as R
from nav_msgs.msg import Path
from nav_2d_msgs.msg import Pose2DStamped

from sensor_msgs.msg import LaserScan

BASIC_SPEED = 1.7825


class PurePursuitClient(Node):
    def __init__(self):
        super().__init__("pure_pursuit_node")
        self.get_logger().info("Pure Pursuit Client has been started")

        qos_policy = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.path_cli = self.create_client(SetWaypoints, "get_path")
        while not self.path_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Wait for Path service...")

        # origin is added to the world path by processing the path
        self.world_path = None
        self.origin = None  # origin is just first node in path
        self.has_initialized_position = False
        self.lookahead = 2.2
        self.current_goal = (0, 0)
        self.current_goal_speed = 1.0
        self.next_position_index_global = 0
        self.path_according_to_vehicle_rotation = []
        self.back_transformation_goal_point = []
        self.previous_curvature = 0.0001

        self.request_path()

        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped, "/pose", self.pose_callback, qos_policy
        )

        self.path_pub = self.create_publisher(Path, "/vehicle_path", 10)
        self.vehicle_path = Path()
        self.vehicle_path.header.frame_id = "map"

        self.point_pub = self.create_publisher(PoseStamped, "/point", 10)

        self.twist_pub = self.create_publisher(
            TwistStamped, "/bicycle_steer/reference", qos_policy
        )

    def request_path(self):
        self.get_logger().info("Send service request for fixed path...")
        req = SetWaypoints.Request()
        future = self.path_cli.call_async(req)
        future.add_done_callback(self.handle_path_response)

    def handle_path_response(self, future):
        try:
            response = future.result()
            self.world_path = response.path
            """
            self.world_path = [
                ([1.0, 1.0], 1.0),
                ([1.0, 1.0], 1.0),
                ([1.0, 1.0], 1.0),
                ([1.0, 1.0], 1.0),
            ]
            """
            # self.get_logger().info(f"Path received: {self.world_path}")
            self.get_logger().info("Path received.")
        except Exception as e:
            self.get_logger().error(f"Service call failed: {e}")

    def pose_callback(self, pose_msg: PoseWithCovarianceStamped):

        q = pose_msg.pose.pose.orientation
        rotation = R.from_quat([q.x, q.y, q.z, q.w])

        position = np.array(
            [
                pose_msg.pose.pose.position.x,
                pose_msg.pose.pose.position.y,
                pose_msg.pose.pose.position.z,
            ]
        )
        # self.get_logger().info(f"prev_position: {position}")
        dt = 0.15
        # alpha = 2 * np.arctan2(q.z, q.w)
        alpha = 0 if not self.has_initialized_position else 2 * np.arctan2(q.z, q.w)
        omega = self.current_goal_speed * BASIC_SPEED * self.previous_curvature
        theta = omega * dt  # Drehwinkel nach dt Sekunden
        d = self.current_goal_speed * BASIC_SPEED * dt
        position[0] = position[0] + d*np.cos(alpha+theta)
        position[1] = position[1] + d*np.sin(alpha+theta)

        # transform the points according to the vehicle rotation
        # self.get_logger().info(f"position: {position}")

        self.path_according_to_vehicle_rotation = []

        for path_point in self.world_path:
            point = np.array([path_point.x, path_point.y, 0.0])
            speed = path_point.speed_sector

            translated_point = np.array(
                [point[0] - position[0], point[1] - position[1], point[2] - position[2]]
            )
            rotated_point = rotation.inv().apply(translated_point)
            self.path_according_to_vehicle_rotation.append((rotated_point, speed))

        # find where I am
        if not self.has_initialized_position:
            # consider only the points in front (faster) with the dot product
            points_in_front = []
            unit_vector_car = rotation.apply([1.0, 0.0, 0.0])
            unit_vector_car = unit_vector_car[:2]
            for i, (point, speed) in enumerate(self.path_according_to_vehicle_rotation):
                if np.dot(unit_vector_car, point[:2]) > 0:
                    points_in_front.append((point, i))

            points, indices = zip(*points_in_front)

            distances = np.linalg.norm([pt[:2] for pt in points], axis=1)
            # self.get_logger().info(f"distances: {distances}")

            index_local = np.argmin(np.abs(distances - self.lookahead))
            if distances[index_local] - self.lookahead >= 0:
                index_local -= 1

            B = points[index_local]  # closer than lookahead
            C = points[index_local+1]  # further than lookahead
            d = self.lookahead  # distance

            delta = C - B

            # Quadratische Gleichung: ||B + t * delta|| = d
            a = np.dot(delta, delta)
            b = 2 * np.dot(B, delta)
            c = np.dot(B, B) - d**2

            # Lösung der quadratischen Gleichung
            t_values = np.roots([a, b, c])

            # Wähle die gültige Lösung (falls vorhanden)
            t_valid = [t for t in t_values if 0 <= t <= 1]

            if t_valid:
                t = t_valid[0]  # Wähle eine gültige Lösung
                self.current_goal = B + t * delta  # goal point

            # self.get_logger().info(f"index local: {index_local}")

            self.next_position_index_global = indices[index_local]

            point = self.world_path[self.next_position_index_global]
            # self.current_goal = np.array([point.x, point.y])
            self.get_logger().info(f"current goal: {self.current_goal}")

            self.has_initialized_position = True
        else:
            # self.current_goal_speed = self.path_according_to_vehicle_rotation[self.next_position_index_global][1]
            # self.get_logger().warn(f"speed sector: {self.current_goal_speed}")
            # self.lookahead = 2.0 + self.current_goal_speed * 0.2
            # transform the next 10 points according to the vehicle rotation
            next_indices = []
            for i in range(10):
                next_index = (self.next_position_index_global + i) % len(
                    self.path_according_to_vehicle_rotation
                )
                next_indices.append(next_index)

            next_10_points = []
            for i in next_indices:
                point, speed = self.path_according_to_vehicle_rotation[i]
                next_10_points.append((point, speed))

            points_only = [pt for (pt, _) in next_10_points]

            distances = np.linalg.norm([pt[:2] for (pt, _) in next_10_points], axis=1)
            # self.get_logger().info(f"distances: {distances}")

            index_local = np.argmin(np.abs(distances - self.lookahead))
            self.next_position_index_global = next_indices[index_local]
            while np.linalg.norm(self.path_according_to_vehicle_rotation[self.next_position_index_global][0]) - self.lookahead >= 0:
                self.next_position_index_global = (self.next_position_index_global - 1) % len(self.path_according_to_vehicle_rotation)

            B = self.path_according_to_vehicle_rotation[self.next_position_index_global][0]  # closer than lookahead
            C = self.path_according_to_vehicle_rotation[(self.next_position_index_global + 1) % len(self.path_according_to_vehicle_rotation)][0] # further than lookahead
            d = self.lookahead  # distance
            delta = C - B

            # Quadratische Gleichung: ||B + t * delta|| = d
            a = np.dot(delta, delta)
            b = 2 * np.dot(B, delta)
            c = np.dot(B, B) - d**2

            # Lösung der quadratischen Gleichung
            t_values = np.roots([a, b, c])

            # Wähle die gültige Lösung (falls vorhanden)
            t_valid = [t for t in t_values if 0 <= t <= 1]

            if t_valid:
                t = t_valid[0]  # Wähle eine gültige Lösung
                self.current_goal = B + t * delta  # goal point
            else:
                self.get_logger().warn(f"error: {t_values}, B: {B}, C: {C}")
            # self.current_goal, self.current_goal_speed = next_10_points[index_local]

            # self.next_position_index_global = next_indices[index_local]
            # self.get_logger().info(f"index local: {index_local}")

            #point = self.world_path[self.next_position_index_global]
            #self.current_goal = np.array([point.x, point.y])
            # self.get_logger().info(f"current goal: {self.current_goal}")

        L = np.sqrt(
            (self.current_goal[0]) ** 2
            + (self.current_goal[1]) ** 2
        )

        y = self.current_goal[1]
        radius = L**2 / (2 * y)

        curvature = 1.0 / radius 
        omega = curvature * self.current_goal_speed * BASIC_SPEED
        self.previous_curvature = curvature

        # self.get_logger().info(f"curvature {curvature}")

        twist_msg = TwistStamped()
        twist_msg.header.stamp = self.get_clock().now().to_msg()

        twist_msg.twist.linear.x = BASIC_SPEED * self.current_goal_speed
        twist_msg.twist.angular.z = omega

        # self.get_logger().info(f"speed {twist_msg.twist.linear.x }")
        # self.get_logger().info(f"steering {twist_msg.twist.angular.z}")

        # self.get_logger().info(f"current goal: {self.current_goal}")
        # self.get_logger().info(f"current point: {position}")

        self.twist_pub.publish(twist_msg)

        goal_vehicle_frame = np.array([self.current_goal[0], self.current_goal[1], 0.0])
        goal_world_frame = rotation.apply(goal_vehicle_frame) + position

        pose_stamped = PoseStamped()
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        pose_stamped.header.frame_id = "map"

        pose_stamped.pose.position.x = goal_world_frame[0]
        pose_stamped.pose.position.y = goal_world_frame[1]
        pose_stamped.pose.position.z = 0.0

        # Orientierung: "keine Rotation" als Default
        pose_stamped.pose.orientation.x = 0.0
        pose_stamped.pose.orientation.y = 0.0
        pose_stamped.pose.orientation.z = 0.0
        pose_stamped.pose.orientation.w = 1.0

        self.vehicle_path.header.stamp = pose_stamped.header.stamp
        self.vehicle_path.poses.append(pose_stamped)
        self.path_pub.publish(self.vehicle_path)

        """
        self.point = PoseStamped()
        self.point.header.frame_id = "map"

        self.point.header.stamp = self.get_clock().now().to_msg()
        self.point.pose.position.x = goal_world_frame[0]
        self.point.pose.position.y = goal_world_frame[1]
        self.point.pose.position.z = 0.0

        self.point.pose.orientation.x = 0.0
        self.point.pose.orientation.y = 0.0
        self.point.pose.orientation.z = 0.0
        self.point.pose.orientation.w = 1.0

        self.point_pub.publish(self.point)
        """

def main():
    rclpy.init()

    node = PurePursuitClient()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
