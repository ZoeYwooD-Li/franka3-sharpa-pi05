"""Passive polling of native Sharpa cached fingertip frames on owned SDK handles."""

from collections import Counter
import logging
import math
import os
import threading
import time

import numpy as np

from .latent_recording import clocks, process_writer

LOG = logging.getLogger(__name__)


def pack_frame(frame, side, route, serial):
    image = frame.deformation
    deformation = None
    if image is not None:
        data = image.data
        pixels = np.frombuffer(data, dtype=np.uint8).copy() if isinstance(data, (bytes, bytearray, memoryview)) else np.array(data)
        if image.encoding == "mono8" and pixels.size == image.height * image.width:
            pixels = pixels.reshape(image.height, image.width)
        deformation = {"encoding": image.encoding, "width": image.width, "height": image.height, "pixels": pixels}
    return {
        "kind": "tactile", "side": side, "finger": route, "serial": serial,
        "sensor_id": str(frame.sensor_id) if getattr(frame, "sensor_id", None) is not None else None,
        "frame_index": int(frame.frame_index), "sdk_timestamp_s": float(frame.timestamp_s),
        "wrench": np.array(frame.wrench) if frame.wrench is not None else None,
        "deformation": deformation,
    }


def start_sdk_tactile(executor, stop_event):
    hz = float(os.getenv("SHARPA_LATENT_SDK_TACTILE_HZ", "0"))
    if hz == 0:
        return None
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("SHARPA_LATENT_SDK_TACTILE_HZ must be positive or zero")
    # These routes come from trex/tactile.py in the existing SDK integration
    # branch; override on an installation with different physical routes.
    routes = tuple(dict.fromkeys(route.strip() for route in
                   os.getenv("SHARPA_LATENT_TACTILE_ROUTES", "thumb,index,middle,ring,pinky").split(",") if route.strip()))
    if not routes:
        raise ValueError("No configured Sharpa tactile routes")
    writer = process_writer("sdk-tactile")
    if writer is None:
        return None

    def poll():
        hands = (("left", executor.left, executor.cfg.left_serial),
                 ("right", executor.right, executor.cfg.right_serial))
        counts, skipped, errors = Counter(), Counter(), Counter()
        previous, first_ns, last_ns = {}, {}, {}
        writer.metadata.update(poll_hz=hz, routes=list(routes))
        try:
            while not stop_event.is_set():
                now = time.monotonic()
                for side, hand, serial in hands:
                    for route in routes:
                        if stop_event.is_set():
                            return
                        key = f"{side}/{route}"
                        try:
                            if not getattr(hand, "tactile_available", False):
                                raise RuntimeError("SDK tactile stream unavailable on existing handle")
                            frame = hand.read_tactile(route, timeout_s=0.0)
                            if frame is None:
                                continue
                            index = int(frame.frame_index)
                            last = previous.get(key)
                            if last == index:
                                continue
                            stamp = clocks()
                            sample = pack_frame(frame, side, route, serial)
                            if last is not None and last < index:
                                skipped[key] += index - last - 1
                            previous[key] = index
                            counts[key] += 1
                            first_ns.setdefault(key, stamp["monotonic_ns"])
                            last_ns[key] = stamp["monotonic_ns"]
                            writer.submit("sensor", sample, stream=key, capture_clock=stamp)
                        except Exception as error:
                            errors[key] += 1
                            if errors[key] == 1:
                                LOG.warning("Cannot read measured Sharpa tactile stream %s: %s", key, error)
                stop_event.wait(max(0, 1 / hz - (time.monotonic() - now)))
        finally:
            writer.metadata.update(received_by_route=dict(counts), skipped_by_frame_index=dict(skipped),
                                   read_errors_by_route=dict(errors), first_receive_ns=first_ns,
                                   last_receive_ns=last_ns)

    thread = threading.Thread(target=poll, name="latent-sdk-tactile", daemon=True)
    thread.start()
    return thread
