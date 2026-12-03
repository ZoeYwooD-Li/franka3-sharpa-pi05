"""Read, align, and label recorded tomato episodes without ROS or JAX."""

import argparse
import io
import json
from pathlib import Path
import sqlite3

import numpy as np

from .latent_recording import SOURCES, atomic_json, clocks, episode_path


def unpack(metadata, blob):
    packet = json.loads(metadata)
    with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
        def read(value):
            if isinstance(value, dict):
                if set(value) == {"array"}:
                    key = value["array"]
                    array = arrays[key]
                    if packet["arrays"][key]["storage_dtype"] == "bfloat16":
                        try:
                            from ml_dtypes import bfloat16
                        except ImportError:
                            # Lossless numerical reconstruction on ROS-only environments.
                            return (array.astype(np.uint32) << 16).view(np.float32)
                        return array.view(bfloat16)
                    return array
                return {key: read(child) for key, child in value.items()}
            if isinstance(value, list):
                return [read(child) for child in value]
            return value
        return read(packet["data"]), packet["arrays"]


class Episode:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()

    def events(self, source, event, *, inference_id=None, after=None, before=None, stream=None,
               source_at=None, limit=None, newest=False):
        if source not in SOURCES:
            raise ValueError(source)
        path = self.directory / f"{source}.sqlite3"
        if not path.is_file():
            return
        filters = ["event = ?"]
        parameters = [event]
        for condition, value in (("inference_id = ?", inference_id), ("monotonic_ns > ?", after),
                                 ("monotonic_ns <= ?", before), ("stream = ?", stream),
                                 ("source_ns = ?", source_at)):
            if value is not None:
                filters.append(condition)
                parameters.append(value)
        order = "DESC" if newest else "ASC"
        sql = ("SELECT inference_id, monotonic_ns, unix_ns, metadata, payload FROM events WHERE "
               + " AND ".join(filters) + f" ORDER BY monotonic_ns {order}")
        if limit is not None:
            sql += " LIMIT ?"
            parameters.append(limit)
        from contextlib import closing

        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            for trial_id, monotonic, unix, metadata, payload in db.execute(sql, parameters):
                yield {"inference_id": trial_id, "monotonic_ns": monotonic, "unix_ns": unix,
                       "data": unpack(metadata, payload)[0]}

    def inference(self, inference_id):
        return next(self.events("policy", "inference", inference_id=inference_id), None)

    def layer(self, inference_id, layer, *, branch="action_expert", step=None, view=None):
        capture = self.inference(inference_id)["data"]["activations"]
        if branch == "vlm":
            return capture["vlm"][layer]
        if branch == "vision":
            return capture["vision"][view][layer]
        if branch != "action_expert":
            raise ValueError(branch)
        if step is None:
            return capture["action_expert"][:, layer]
        matches = np.flatnonzero(capture["denoising_steps"] == step)
        if not len(matches):
            raise KeyError(f"Denoising step {step} was not captured")
        return capture["action_expert"][matches[0], layer]

    def aligned(self, inference_id, *, depth_max_age_ns=200_000_000):
        inference = self.inference(inference_id)
        if inference is None:
            raise KeyError(inference_id)
        request = inference["data"]["request"]
        captured = request.get("captured_monotonic_ns")
        previous = None if captured is None else next(
            self.events("runtime", "request", before=captured, newest=True, limit=1), None)
        start = previous["data"].get("captured_monotonic_ns") if previous else None
        sensor_status = self.directory / "sensors-status.json"
        streams = json.loads(sensor_status.read_text()).get("configured_streams", {}) if sensor_status.exists() else {}
        sensors = {}
        for topic, spec in streams.items():
            kind = spec["kind"]
            if kind == "rgb" and topic == "/cam0/color/image_raw":
                stamp = request.get("topic_stamp_ns", {}).get("cam0")
                sensors[topic] = ([] if stamp is None else list(self.events(
                    "sensors", "sensor", stream=topic, source_at=stamp, limit=1)))
            elif kind in ("depth", "camera_info", "extrinsics") and captured is not None:
                oldest = captured - depth_max_age_ns if kind == "depth" else None
                sensors[topic] = list(self.events("sensors", "sensor", stream=topic,
                                                  after=oldest, before=captured, newest=True, limit=1))
            elif captured is not None:
                sensors[topic] = list(self.events("sensors", "sensor", stream=topic, after=start, before=captured))
        if captured is not None:
            sensors["sdk-tactile"] = list(self.events("sdk-tactile", "sensor", after=start, before=captured))
        motion = list(self.events("motion", "command_sent", inference_id=inference_id))
        own_request = next(self.events("runtime", "request", inference_id=inference_id), None)
        next_request = None if own_request is None else next(
            self.events("runtime", "request", after=own_request["monotonic_ns"], limit=1), None)
        return {"inference": inference, "sensors": sensors, "sensor_receive_window_ns": (start, captured),
                "executed_action": motion, "action_chunk_start": motion[0] if motion else None,
                "action_chunk_end": motion[-1] if motion else None,
                "next_request": next_request,
                "next_observation": next(self.events("runtime", "next_observation",
                                                     inference_id=inference_id), None),
                "postprocessed_action": list(self.events("motion", "postprocessed_chunk", inference_id=inference_id)),
                "state_after_chunk": list(self.events("motion", "state_after_chunk", inference_id=inference_id))}


def image_pixels(event):
    """Read a ROS Image as an array while respecting stride and endianness."""
    fields = event["data"]["fields"]
    encoding = fields["encoding"]
    if encoding in ("rgb8", "bgr8"):
        channels, dtype = 3, np.dtype("uint8")
    else:
        channels = 1
        dtype = np.dtype({"16UC1": "uint16", "mono16": "uint16", "32FC1": "float32", "mono8": "uint8"}[encoding])
    dtype = dtype.newbyteorder(">" if fields["is_bigendian"] else "<")
    width = fields["width"] * channels
    rows = fields["data"][:, :width * dtype.itemsize].copy()
    result = rows.view(dtype).reshape(fields["height"], fields["width"], channels)
    return result[:, :, ::-1] if encoding == "bgr8" else result.squeeze(-1) if channels == 1 else result


def label(root, episode, outcome):
    directory = episode_path(root, episode)
    status_paths = sorted(directory.glob("*-status.json"))
    if not status_paths:
        raise FileNotFoundError(f"No recording producers in {directory}")
    manifest = {"schema_version": 1, "episode_id": episode, "outcome": outcome, "labeled": clocks(),
                "producers": {path.stem.removesuffix("-status"): json.loads(path.read_text()) for path in status_paths}}
    atomic_json(directory / "metadata.json", manifest)
    root = Path(root).expanduser().resolve()
    entries = [json.loads(path.read_text()) for path in sorted((root / "episodes").glob("*/metadata.json"))]
    atomic_json(root / "dataset_manifest.json", {"schema_version": 1, "episodes": [
        {"episode_id": item["episode_id"], "outcome": item["outcome"], "path": f"episodes/{item['episode_id']}"}
        for item in entries
    ]})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    labeling = commands.add_parser("label")
    labeling.add_argument("root", type=Path)
    labeling.add_argument("episode")
    labeling.add_argument("outcome", choices=("success", "failure", "interrupted"))
    reading = commands.add_parser("read")
    reading.add_argument("directory", type=Path)
    reading.add_argument("inference_id")
    reading.add_argument("--branch", choices=("vision", "vlm", "action_expert"), default="action_expert")
    reading.add_argument("--layer", type=int, default=0)
    reading.add_argument("--step", type=int)
    reading.add_argument("--view")
    args = parser.parse_args()
    if args.command == "label":
        print(json.dumps(label(args.root, args.episode, args.outcome), indent=2))
    else:
        episode = Episode(args.directory)
        layer = episode.layer(args.inference_id, args.layer, branch=args.branch, step=args.step, view=args.view)
        aligned = episode.aligned(args.inference_id)
        print(json.dumps({"latent_shape": layer.shape, "dtype": str(layer.dtype),
                          "sensor_samples": {key: len(values) for key, values in aligned["sensors"].items()},
                          "action_shape": aligned["inference"]["data"]["predicted_action_chunk"].shape,
                          "sent_frames": len(aligned["executed_action"])}, indent=2))


if __name__ == "__main__":
    main()
