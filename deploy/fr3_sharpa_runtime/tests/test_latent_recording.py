import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deploy.fr3_sharpa_runtime.latent_dataset import Episode, label
from deploy.fr3_sharpa_runtime.latent_recording import EpisodeWriter, PolicyCapture
from deploy.fr3_sharpa_runtime.train_rtc_model import TrainRTCPi0Config
from openpi.models import pi0, pi0_config
from openpi.shared.nnx_utils import module_jit


@pytest.mark.parametrize("sampler", ["serial", "soft_rtc", "trained_rtc"])
def test_actual_jax_blocks_and_sampler_equivalence(monkeypatch, sampler):
    original = pi0._siglip.Module

    def small_vision(**kwargs):
        return original(**{**kwargs, "variant": "mu/14", "width": 32, "depth": 2,
                           "mlp_dim": 64, "num_heads": 4})

    # Use the actual NNX/Linen bridge, Gemma scan, SigLIP scan and sampler.
    monkeypatch.setattr(pi0._siglip, "Module", small_vision)
    config_type = TrainRTCPi0Config if sampler == "trained_rtc" else pi0_config.Pi0Config
    config = config_type(pi05=True, dtype="bfloat16", action_dim=8, action_horizon=4, max_token_len=6,
                         paligemma_variant="dummy", action_expert_variant="dummy",
                         **({"rtc_max_delay": 2} if sampler == "trained_rtc" else {}))
    model = config.create(jax.random.key(42))
    observation = config.fake_obs()
    noise = jax.random.normal(jax.random.key(2), (1, 4, 8))
    options = {"noise": noise}
    static = ()
    if sampler == "soft_rtc":
        options.update(rtc_actions=jnp.zeros_like(noise), rtc_weights=jnp.ones((1, 4, 1)) * 0.5)
    elif sampler == "trained_rtc":
        options.update(prefix_actions=jnp.zeros_like(noise), prefix_length=2)
        static = ("prefix_length",)
    normal = module_jit(model.sample_actions, static_argnames=static)
    recording = module_jit(model.sample_actions, static_argnames=("capture_mode", "num_steps", *static))
    args = (jax.random.key(3), observation)
    baseline = normal(*args, num_steps=3, **options)
    captured, all_layers = recording(*args, num_steps=3, capture_mode="all_steps", **options)
    final, final_layers = recording(*args, num_steps=3, capture_mode="final_step", **options)
    np.testing.assert_allclose(captured, baseline, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(final, baseline, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(final_layers["action_expert"][0], all_layers["action_expert"][-1])
    np.testing.assert_array_equal(all_layers["denoising_steps"], [0, 1, 2])
    np.testing.assert_array_equal(final_layers["denoising_steps"], [2])
    np.testing.assert_allclose(all_layers["flow_times"], [1, 2/3, 1/3], atol=1e-6)
    assert all_layers["action_expert"].shape == (3, 4, 1, 4, 64)
    assert all_layers["vlm"].shape == (4, 1, 3 * 256 + 6, 64)
    assert all_layers["action_expert"].dtype == jnp.bfloat16
    assert all(array.shape == (2, 1, 256, 32) for array in all_layers["vision"].values())
    assert not np.array_equal(all_layers["vlm"][0], all_layers["vlm"][-1])

    if sampler == "serial":
        from deploy.fr3_sharpa_runtime.timing import TimedPolicy
        from openpi.policies.policy import Policy

        seen = []
        policy = Policy(model, sample_kwargs={"num_steps": 3})
        timed = TimedPolicy(policy)
        request = jax.tree.map(lambda array: np.asarray(array[0]), observation.to_dict())
        request["_latent_context"] = {"inference_id": "policy-route-1"}
        off = timed.infer(request, noise=np.asarray(noise))
        policy.enable_activation_capture("all_steps", lambda *parts: seen.append(parts))
        on = timed.infer(request, noise=np.asarray(noise))
        np.testing.assert_array_equal(on["actions"], off["actions"])
        assert "model_sampling_ms" in on["diagnostic_timing"]
        assert seen[0][1]["inference_id"] == "policy-route-1"
        assert seen[0][2]["action_expert"].shape == all_layers["action_expert"].shape

    def measure(fn, **extra):
        start = time.perf_counter()
        for _ in range(4):
            jax.block_until_ready(fn(*args, num_steps=3, **options, **extra))
        return (time.perf_counter() - start) * 250

    print(sampler, "warm ms baseline/all/final", measure(normal),
          measure(recording, capture_mode="all_steps"), measure(recording, capture_mode="final_step"),
          "max_abs", float(jnp.max(jnp.abs(captured - baseline))))


def test_episode_roundtrip(tmp_path):
    root, trial = tmp_path, "trial-001"
    directory = root / "episodes" / trial
    capture = {"vision": {"head": np.zeros((2, 1, 4, 8), dtype=np.float32)},
               "vlm": np.zeros((2, 1, 6, 8), dtype=np.float32),
               "action_expert": jnp.full((2, 2, 1, 3, 8), 0.125, dtype=jnp.bfloat16),
               "prefix_mask": np.ones((1, 6), dtype=bool), "denoising_steps": np.arange(2),
               "model_observation": {"images": {"head": np.zeros((1, 4, 4, 3), np.float32)}}}
    actions = np.zeros((1, 3, 2), dtype=np.float32)
    context = {"inference_id": "query-1", "captured_monotonic_ns": 100,
               "topic_stamp_ns": {"cam0": 500}}
    actual = {"actions": actions[0]}
    with_writers = {
        "policy": EpisodeWriter(directory, "policy"),
        "runtime": EpisodeWriter(directory, "runtime"),
        "motion": EpisodeWriter(directory, "motion"),
        "sensors": EpisodeWriter(directory, "sensors", queue_size=16, metadata={
            "configured_streams": {"/cam0/color/image_raw": {"kind": "rgb"},
                                   "/main/depth": {"kind": "depth"}, "/actual/touch": {"kind": "tactile"}}
        }),
    }
    PolicyCapture(with_writers["policy"], "pick", ("head",))(
        {"observation/image": np.zeros((4, 4, 3), np.uint8)}, context,
        capture, actions, actual, {}, jax.random.key(0), time.monotonic())

    def submit(source, event, data, tick, **kwargs):
        with_writers[source].submit(event, data, capture_clock={"monotonic_ns": tick, "unix_ns": 1000 + tick}, **kwargs)

    submit("runtime", "request", {"captured_monotonic_ns": 41}, 50, inference_id="previous")
    for topic, value, tick in (
        ("/cam0/color/image_raw", np.arange(12, dtype=np.uint8).reshape(2, 2, 3), 90),
        ("/main/depth", np.arange(4, dtype=np.uint16).reshape(2, 2), 91),
        ("/actual/touch", np.arange(7, dtype=np.int16), 72),
        ("/actual/touch", np.arange(7, dtype=np.int16) + 1, 97),
    ):
        submit("sensors", "sensor", {"fields": {"data": value}, "source_stamp_ns": 500},
               tick, stream=topic)
    submit("motion", "command_sent", {"executed_action": np.ones(2)}, 120, inference_id="query-1")
    submit("motion", "command_sent", {"executed_action": np.ones(2)}, 130, inference_id="query-1")
    for writer in with_writers.values():
        writer.close()
        assert not (writer.failed or writer.dropped)
    episode = Episode(directory)
    aligned = episode.aligned("query-1")
    assert aligned["sensor_receive_window_ns"] == (41, 100)
    assert len(aligned["sensors"]["/actual/touch"]) == 2
    assert aligned["sensors"]["/main/depth"][0]["data"]["fields"]["data"].dtype == np.uint16
    assert aligned["sensors"]["/cam0/color/image_raw"][0]["data"]["fields"]["data"].shape == (2, 2, 3)
    assert aligned["action_chunk_start"]["monotonic_ns"] == 120
    assert aligned["action_chunk_end"]["monotonic_ns"] == 130
    assert aligned["inference"]["data"]["predicted_action_chunk"].shape == (1, 3, 2)
    np.testing.assert_array_equal(episode.layer("query-1", 1, step=0), capture["action_expert"][0, 1])
    label(root, trial, "success")
    assert json.loads((root / "dataset_manifest.json").read_text())["episodes"][0]["outcome"] == "success"


def test_sdk_frame_preserves_native_data():
    from types import SimpleNamespace
    from deploy.fr3_sharpa_runtime.latent_tactile import pack_frame

    frame = SimpleNamespace(
        sensor_id="sensor-427", frame_index=18, timestamp_s=42.5,
        wrench=np.arange(9, dtype=np.float64),
        deformation=SimpleNamespace(data=bytes(range(6)), height=2, width=3, encoding="mono8"),
    )
    packed = pack_frame(frame, "right", "custom-route", "serial-1")
    assert packed["sdk_timestamp_s"] == 42.5
    assert packed["sensor_id"] == "sensor-427"
    assert packed["wrench"].dtype == np.float64
    np.testing.assert_array_equal(packed["deformation"]["pixels"], [[0, 1, 2], [3, 4, 5]])


def test_depth_decoder_preserves_unit_scale_and_endianness():
    from deploy.fr3_sharpa_runtime.latent_dataset import image_pixels

    image = np.array([[0x102, 0x708, 0], [0xFED, 0x102, 0]], dtype=">u2")
    event = {"data": {"fields": {"encoding": "16UC1", "is_bigendian": True,
                                  "width": 2, "height": 2, "data": image.view(np.uint8)}}}
    np.testing.assert_array_equal(image_pixels(event), [[0x102, 0x708], [0xFED, 0x102]])


def test_deployment_dimensions_without_allocating_checkpoint():
    from flax import nnx

    config = pi0_config.Pi0Config(pi05=True, action_dim=58, action_horizon=50, max_token_len=256)

    def trace(rng):
        model = config.create(rng)
        return model.sample_actions(rng, config.fake_obs(), capture_mode="all_steps")

    actions, capture = nnx.eval_shape(trace, jax.random.key(0))
    assert actions.shape == (1, 50, 58)
    assert capture["vlm"].shape == (18, 1, 1024, 2048)
    assert capture["action_expert"].shape == (10, 18, 1, 50, 1024)
    assert all(array.shape == (27, 1, 256, 1152) for array in capture["vision"].values())


def test_full_queue_and_invalid_payload_report_loss(tmp_path):
    from threading import Event

    writer = EpisodeWriter(tmp_path, "policy", queue_size=1)
    entered, release = Event(), Event()

    def slow_payload():
        entered.set()
        if not release.wait(3):
            raise TimeoutError("Synthetic wait was not released")
        return {"actions": np.ones((1, 2))}

    try:
        writer.submit("inference", slow_payload, inference_id="first")
        assert entered.wait(3)
        writer.submit("inference", {"invalid": object()}, inference_id="bad")
        writer.submit("inference", {"actions": np.zeros((1, 2))}, inference_id="dropped")
    finally:
        release.set()
        writer.close()
    status = json.loads(writer.status_path.read_text())
    assert (status["written"], status["failed"], status["dropped"]) == (1, 1, 1)
    assert Episode(tmp_path).inference("first") is not None
    assert Episode(tmp_path).inference("dropped") is None
