import pytest
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Point, Quaternion
from global_planner.msg import PathPoint
from sensor_msgs.msg import LaserScan

from pure_pursuit.pure_pursuit import PurePursuitClient


# Test-Waypoints erstellen
def create_test_path():
    path_points = []
    waypoints = [
        (0.0, 0.0, 0.0, 1.0),
        (1.0, 1.0, 0.0, 1.0),
        (2.0, 2.0, 0.0, 1.0),
        (3.0, 1.0, 0.0, 1.0),
    ]

    for wp in waypoints:
        point = Point(x=wp[0], y=wp[1], z=wp[2])
        path_points.append((point, wp[3]))  # Punkt und Geschwindigkeit

    return path_points


# Test-Callback-Funktion
def test_pure_pursuit_node():
    rclpy.init()

    # Erstelle den PurePursuitNode
    node = PurePursuitClient()

    # Manuelles Setzen des Pfads
    test_path = create_test_path()

    # Mock für den Response
    class MockResponse:
        def __init__(self, path):
            self.path = path

    # Simulation der Antwort des Service
    response = MockResponse(test_path)
    node.handle_path_response(response)

    # Testpose erstellen
    pose = PoseStamped()
    pose.pose.position.x = 0.5
    pose.pose.position.y = 0.5
    pose.pose.position.z = 0.0
    pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)

    # Pose Callback aufrufen
    node.pose_callback(pose)

    # Überprüfen, ob der Node das erwartete Verhalten zeigt (z.B. Twist-Nachricht senden)
    assert (
        node.twist_pub.get_num_connections() > 0
    )  # Beispiel-Überprüfung: sicherstellen, dass der Publisher verbunden ist

    # Hier könntest du auch weitere Assertions hinzufügen, z.B. den Wert des Twist-Befehls überprüfen

    # Stoppe den Node
    rclpy.shutdown()


# Test mit pytest ausführen
@pytest.mark.parametrize("node", [PurePursuitClient])
def test_node_behavior(node):
    test_pure_pursuit_node()
