"""Per-episode asynchronous inference, observation, and command recording."""

import atexit
import io
import json
import logging
import os
from pathlib import Path
import queue
import re
import shutil
import sqlite3
import threading
import time

import numpy as np

LOG = logging.getLogger(__name__)
MODES = ("all_steps", "final_step")
SOURCES = ("policy", "runtime", "motion", "sensors", "sdk-tactile")


def clocks():
    return {"monotonic_ns": time.monotonic_ns(), "unix_ns": time.time_ns()}


def episode_path(root, episode):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", episode):
        raise ValueError("Episode ID must be lowercase ASCII letters, numbers and hyphens")
    return Path(root).expanduser().resolve() / "episodes" / episode


def settings():
    if os.environ.get("SHARPA_ENABLE_LATENT_RECORDING") != "1":
        return None
    root = os.environ["SHARPA_LATENT_ROOT"]
    episode = os.environ["SHARPA_LATENT_EPISODE"]
    mode = os.getenv("SHARPA_LATENT_MODE", "all_steps")
    storage = os.getenv("SHARPA_LATENT_DTYPE", "native")
    if mode not in MODES or storage not in ("native", "float16"):
        raise ValueError("Invalid SHARPA_LATENT_MODE or SHARPA_LATENT_DTYPE")
    return episode_path(root, episode), mode, storage


def atomic_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def token_layout(data, image_keys):
    offset = 0
    segments = []
    for camera in image_keys:
        layers = data["vision"][camera]
        count = layers.shape[-2]
        segments.append({"kind": "visual", "image_key": camera, "start": offset, "stop": offset + count})
        offset += count
    count = data["prefix_mask"].shape[-1]
    if offset < count:
        segments.append({"kind": "tokenized_prompt", "start": offset, "stop": count,
                         "includes_discretized_proprio_when_configured": True})
    return segments


def packet(data, storage):
    arrays, specs = {}, {}

    def visit(value, path):
        if isinstance(value, dict):
            return {key: visit(item, (*path, key)) for key, item in value.items()}
        if hasattr(value, "dtype") and hasattr(value, "shape"):
            array = np.asarray(value)
            original = str(array.dtype)
            if path[:2] in (("activations", "vlm"), ("activations", "action_expert"),
                            ("activations", "vision")) and storage == "float16":
                array = array.astype(np.float16)
            stored = str(array.dtype)
            if stored == "bfloat16":
                array = array.view(np.uint16)
            key = "/".join(path)
            arrays[key] = array
            specs[key] = {"shape": list(array.shape), "original_dtype": original,
                          "storage_dtype": stored, "container_dtype": str(array.dtype)}
            return {"array": key}
        if isinstance(value, (tuple, list)):
            return [visit(item, (*path, str(index))) for index, item in enumerate(value)]
        return value

    tree = visit(data, ())
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return json.dumps({"data": tree, "arrays": specs}), buffer.getbuffer()


class EpisodeWriter:
    """One SQLite file per producer. Each committed event survives interruption."""

    def __init__(self, directory, source, *, storage="native", queue_size=2, metadata=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.source, self.storage = source, storage
        self.queue = queue.Queue(maxsize=queue_size)
        self.dropped = self.failed = self.written = self.bytes = 0
        self.error = None
        self.write_time_ns = 0
        self.closed = False
        self.path = self.directory / f"{source}.sqlite3"
        self.status_path = self.directory / f"{source}-status.json"
        # A new episode ID prevents two writers sharing a source and preserves
        # partial data when a process is restarted.
        self.path.touch(exist_ok=False)
        self.metadata = {"started": clocks(), "free_bytes_at_start": shutil.disk_usage(self.directory).free,
                         **(metadata or {})}
        self.status("open")
        if self.metadata["free_bytes_at_start"] < 1024**3:
            LOG.warning("Episode %s has less than 1 GiB free", self.directory)
        self.thread = threading.Thread(target=self._write, name=f"latent-{source}", daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def status(self, result):
        atomic_json(self.status_path, {**self.metadata, "status": result, "written": self.written,
                                      "dropped": self.dropped, "failed": self.failed,
                                      "bytes": self.bytes, "write_time_ns": self.write_time_ns,
                                      "error": self.error, "updated": clocks()})

    def submit(self, event, data, *, inference_id=None, capture_clock=None, stream=None):
        if self.closed:
            return
        try:
            self.queue.put_nowait((event, inference_id, capture_clock or clocks(), stream, data))
        except queue.Full:
            self.dropped += 1
            if self.dropped & (self.dropped - 1) == 0:
                LOG.error("Latent recording queue full (%s), cumulative dropped=%d", self.source, self.dropped)

    def _write(self):
        try:
            with sqlite3.connect(self.path) as db:
                db.execute("""CREATE TABLE events (
                    seq INTEGER PRIMARY KEY, event TEXT, inference_id TEXT, monotonic_ns INTEGER,
                    unix_ns INTEGER, stream TEXT, source_ns INTEGER, metadata TEXT, payload BLOB)""")
                db.execute("CREATE INDEX event_time ON events(event, monotonic_ns)")
                db.execute("CREATE INDEX stream_source ON events(stream, source_ns)")
                db.execute("CREATE INDEX inference_event ON events(inference_id, event)")
                db.commit()
                reported_errors = (0, 0)
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    event, inference_id, stamp, stream, data = item
                    try:
                        write_started = time.monotonic_ns()
                        data = data() if callable(data) else data
                        metadata, payload = packet(data, self.storage)
                        db.execute("INSERT INTO events VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?)",
                                   (event, inference_id, stamp["monotonic_ns"], stamp["unix_ns"], stream, data.get("source_stamp_ns"), metadata, payload))
                        db.commit()
                        self.written += 1
                        self.bytes += len(payload)
                        self.write_time_ns += time.monotonic_ns() - write_started
                    except Exception as error:
                        db.rollback()
                        self.failed += 1
                        self.error = str(error)
                        LOG.exception("Failed recording %s event %s, cumulative failed=%d", self.source, event, self.failed)
                    error_counts = (self.failed, self.dropped)
                    if reported_errors != error_counts or self.written % 32 == 1:
                        self.status("open")
                        reported_errors = error_counts
        except Exception as error:
            self.error = str(error)
            LOG.exception("Latent writer %s stopped", self.source)

    def close(self):
        if self.closed:
            return
        self.closed = True
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        self.failed += sum(item is not None for item in list(self.queue.queue))
        self.status("closed" if self.error is None else "error")
        atexit.unregister(self.close)


def open_writer(source, *, metadata=None):
    try:
        config = settings()
        if config:
            directory, mode, storage = config
            return EpisodeWriter(directory, source, storage=storage, queue_size=2 if source == "policy" else 512,
                                 metadata={"capture_mode": mode, "storage": storage, **(metadata or {})})
    except Exception:
        LOG.exception("Could not initialize latent recording producer %s", source)
    return None


class PolicyCapture:
    def __init__(self, writer, default_prompt, image_keys):
        self.writer = writer
        self.default_prompt = default_prompt
        self.image_keys = tuple(image_keys)

    def __call__(self, obs, context, capture, raw, result, sample_kwargs, rng, start):
        import uuid

        try:
            from jax.random import key_data

            context = dict(context or {})
            inference_id = context.pop("inference_id", None) or uuid.uuid4().hex
            stamp = clocks()
            result["latent_inference_id"] = inference_id
            self.writer.submit("inference", {
                "inference_id": inference_id, "observation_id": inference_id, "action_chunk_id": inference_id,
                "control_frequency_hz": 30, "request": context,
                "prompt": obs.get("prompt", self.default_prompt),
                "observation": {key: value for key, value in obs.items() if key.startswith("observation/")},
                "token_layout": token_layout(capture, self.image_keys),
                "action_token_layout": [{"kind": "action_horizon", "start": 0, "stop": raw.shape[-2]}],
                "activations": capture, "predicted_action_chunk": raw,
                "policy_output_action_chunk": result["actions"], "policy_rng_key": key_data(rng),
                "sampler_arguments": sample_kwargs,
                "model_sampling_start_monotonic_ns": round(start * 1e9),
                "policy_output_ready": stamp,
            }, inference_id=inference_id, capture_clock=stamp)
        except Exception:
            self.writer.failed += 1
            LOG.exception("Could not enqueue policy activation capture")


_PROCESS_WRITERS = {}


def process_writer(source):
    if os.environ.get("SHARPA_ENABLE_LATENT_RECORDING") == "1":
        if source not in _PROCESS_WRITERS:
            _PROCESS_WRITERS[source] = open_writer(source)
        return _PROCESS_WRITERS[source]
    return None
