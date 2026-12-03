"""Read-only ROS-side recorder. Run beside the existing deployment processes."""

import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from .latent_recording import clocks, open_writer
from .ros_observation import TOPICS

KNOWN_STREAMS = {
    TOPICS["cam0"]: {"kind": "rgb", "type": "sensor_msgs/msg/Image"},
    **{TOPICS[key]: {"kind": "robot_state", "type": "sensor_msgs/msg/JointState"}
       for key in ("left_arm", "right_arm", "left_hand", "right_hand")},
}


def message_fields(message):
    if hasattr(message, "get_fields_and_field_types"):
        return {key: message_fields(getattr(message, key))
                for key in message.get_fields_and_field_types()}
    if isinstance(message, (bytes, bytearray, array, np.ndarray)):
        return np.frombuffer(message, dtype=np.uint8) if isinstance(message, (bytes, bytearray)) else np.asarray(message)
    if isinstance(message, (list, tuple)):
        return [message_fields(item) for item in message]
    return message


def sensor_payload(topic, spec, raw, cls):
    from rclpy.serialization import deserialize_message

    message = deserialize_message(raw, cls)
    stamp = getattr(getattr(message, "header", None), "stamp", None)
    source_ns = None if stamp is None else stamp.sec * 1_000_000_000 + stamp.nanosec
    fields = message_fields(message)
    if spec["type"] == "sensor_msgs/msg/Image":
        # Retain bytes (including row padding) and every ROS format field.
        fields["data"] = np.asarray(fields["data"], dtype=np.uint8).reshape(message.height, message.step)
    return {"topic": topic, **spec, "source_stamp_ns": source_ns,
            "fields": fields, "cdr": np.frombuffer(raw, dtype=np.uint8)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=Path, help="JSON mapping of observed ROS topics to kind/type and calibration")
    parser.add_argument("--discover", action="store_true", help="List the active typed ROS graph and exit")
    parser.add_argument("--discovery-seconds", type=float, default=3.0)
    args = parser.parse_args()

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rosidl_runtime_py.utilities import get_message

    rclpy.init()
    node = rclpy.create_node("tomato_latent_recorder")
    writer = None
    try:
        deadline = time.monotonic() + args.discovery_seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        graph = dict(node.get_topic_names_and_types())
        if args.discover:
            print(json.dumps(graph, indent=2))
            return
        streams = {**KNOWN_STREAMS, **(json.loads(args.streams.read_text()) if args.streams else {})}
        # Discover only streams under the actual main-camera namespace.
        # Explicit configuration wins where drivers expose multiple candidates.
        for topic, types in graph.items():
            if not topic.startswith("/cam0/") or topic in streams:
                continue
            if "depth" in topic and "sensor_msgs/msg/Image" in types:
                streams[topic] = {"kind": "depth", "type": "sensor_msgs/msg/Image", "unit": None}
            elif "sensor_msgs/msg/CameraInfo" in types:
                streams[topic] = {"kind": "camera_info", "type": "sensor_msgs/msg/CameraInfo"}
        classes = {}
        unavailable = {}
        for topic, spec in streams.items():
            if spec["type"] not in graph.get(topic, []):
                unavailable[topic] = "configured type not advertised"
            else:
                classes[topic] = get_message(spec["type"])
        writer = open_writer("sensors", metadata={"configured_streams": streams, "graph": graph,
                                                    "unavailable_at_start": unavailable})
        if writer is None:
            raise RuntimeError("Enable latent recording and set a new episode ID")
        counts = Counter()
        first, last = {}, {}

        def capture(topic, raw):
            stamp = clocks()
            counts[topic] += 1
            first.setdefault(topic, stamp["monotonic_ns"])
            last[topic] = stamp["monotonic_ns"]
            writer.submit("sensor", lambda: sensor_payload(topic, streams[topic], raw, classes[topic]),
                          capture_clock=stamp, stream=topic)

        for topic, cls in classes.items():
            qos = (QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              reliability=ReliabilityPolicy.RELIABLE)
                   if streams[topic].get("transient_local") else qos_profile_sensor_data)
            node.create_subscription(cls, topic, lambda raw, selected=topic: capture(selected, raw),
                                     qos, raw=True)
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        finally:
            writer.metadata["received_by_topic"] = {
                topic: {"samples": counts[topic],
                        "measured_receive_hz": ((counts[topic] - 1) * 1e9 / (last[topic] - first[topic])
                                                if counts[topic] > 1 and last[topic] > first[topic] else None)}
                for topic in streams
            }
    finally:
        if writer:
            writer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
