"""Checkpoint-level offline A/B with the production policy and fixed RNG."""

import os
from pathlib import Path
import resource
import time

import jax
import numpy as np


def rss_bytes():
    with Path("/proc/self/statm").open() as stream:
        return int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def benchmark(policy, observation, *, mode, static_argnames, iterations, contexts):
    report = {}
    fixed_rng = jax.random.key(174)
    for name, context in contexts.items():
        phases = {}
        for recording in (False, True):
            captured_bytes = 0

            def sample(_obs, _ctx, activations, *_):
                nonlocal captured_bytes
                captured_bytes = sum(array.size * array.dtype.itemsize
                                     for array in jax.tree.leaves(activations))

            if recording:
                policy.enable_activation_capture(mode, sample, static_argnames=static_argnames)
            else:
                policy._recording_sampler = None
                policy._recording_sink = None
            rss_before = rss_bytes()
            device_before = jax.devices()[0].memory_stats() or {}
            times = []
            results = []
            for i in range(iterations + 1):
                start = time.perf_counter()
                policy._rng = fixed_rng
                result = policy.infer(observation, rtc_context=context)
                elapsed = (time.perf_counter() - start) * 1000
                if i:
                    times.append(elapsed)
                    results.append(result["actions"])
            device_after = jax.devices()[0].memory_stats() or {}
            phases["enabled" if recording else "disabled"] = {
                "warm_ms_median": float(np.median(times)),
                "warm_ms_p95": float(np.percentile(times, 95)),
                "cpu_rss_before_bytes": rss_before, "cpu_rss_after_bytes": rss_bytes(),
                "cpu_process_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "gpu_allocator_before": device_before, "gpu_allocator_after": device_after,
                "capture_device_payload_bytes": captured_bytes,
            }
            if not recording:
                baseline = np.stack(results)
        actual = np.stack(results)
        phases["max_action_abs_difference"] = float(np.max(np.abs(actual - baseline)))
        phases["actions_match"] = bool(np.allclose(actual, baseline, atol=1e-5, rtol=1e-5))
        phases["warm_added_ms"] = phases["enabled"]["warm_ms_median"] - phases["disabled"]["warm_ms_median"]
        report[name] = phases
    return report


def benchmark_storage(root, *, views, events):
    """Exercise the real writer with native-size BF16 container payloads."""
    from tempfile import TemporaryDirectory

    from .latent_recording import EpisodeWriter

    arrays = {
        "vision": {f"view-{view}": np.ones((27, 1, 256, 1152), np.uint16) for view in range(views)},
        "vlm": np.ones((18, 1, (views + 1) * 256, 2048), np.uint16),
        "action_expert": np.ones((10, 18, 1, 50, 1024), np.uint16),
    }
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with TemporaryDirectory(dir=root) as directory:
        writer = EpisodeWriter(directory, "policy", queue_size=events)
        start = time.perf_counter()
        for step in range(events):
            writer.submit("inference", {"activations": arrays}, inference_id=f"synthetic-{step}")
        writer.close()
        elapsed = time.perf_counter() - start
        return {
            "events": writer.written, "failed": writer.failed, "dropped": writer.dropped,
            "payload_mib_per_event": writer.bytes / max(writer.written, 1) / 2**20,
            "mean_write_ms": writer.write_time_ns / max(writer.written, 1) / 1e6,
            "payload_mib_per_s": writer.bytes / elapsed / 2**20,
            "peak_rss_added_mib": (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024,
            "file_bytes": writer.path.stat().st_size,
        }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Measure SQLite writer overhead with synthetic activations")
    parser.add_argument("directory", type=Path, help="Existing directory on the storage device under test")
    parser.add_argument("--views", type=int, choices=(3, 4), default=3)
    parser.add_argument("--events", type=int, default=3)
    args = parser.parse_args()
    if args.events < 1:
        parser.error("--events must be positive")
    print(json.dumps(benchmark_storage(args.directory, views=args.views, events=args.events), indent=2))
