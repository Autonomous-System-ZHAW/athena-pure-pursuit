from launch import LaunchDescription
from launch_ros.actions import LifecycleNode
from launch_ros.event_handlers import OnStateTransition
from launch import events
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition
from launch.actions import Shutdown, EmitEvent


def generate_launch_description():
    pure_pursuit_node = LifecycleNode(
        package="pure_pursuit",
        executable="pure_pursuit",
        name="pure_pursuit_controller",
        namespace="",
        output="screen",
        on_exit=Shutdown(),
        #        parameters=['config.yaml']
    )

    # configure node
    configure_event = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=events.matches_action(pure_pursuit_node),
            transition_id=Transition.TRANSITION_CONFIGURE,
        )
    )

    # activate node
    activate_event = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=events.matches_action(pure_pursuit_node),
            transition_id=Transition.TRANSITION_ACTIVATE,
        )
    )

    return LaunchDescription([pure_pursuit_node, configure_event, activate_event])
