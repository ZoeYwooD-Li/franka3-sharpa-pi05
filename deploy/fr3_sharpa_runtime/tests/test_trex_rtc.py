import threading

import numpy as np

from deploy.fr3_sharpa_runtime.trex.contract import IMAGE_SIZE, URDF_SHA256
from deploy.fr3_sharpa_runtime.trex.rtc import TrexRTCController


def _measured():
    return np.r_[np.array([0., -0.35, 0., -1.8, 0., 2., 0.]), np.zeros(22),
                 np.array([0., 0.35, 0., -1.8, 0., 2., 0.]), np.zeros(22)]


def _actions(hand=0.1):
    actions = np.zeros((16, 62), dtype=np.float32)
    actions[:, 3:9] = [1, 0, 0, 0, 1, 0]
    actions[:, 9:31] = hand
    actions[:, 34:40] = [1, 0, 0, 0, 1, 0]
    actions[:, 40:62] = hand
    return actions


class FakeClient:
    lock = threading.Lock()
    next_id = 1
    fast_calls = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def hello(self):
        return {"action_shape": [16, 62], "urdf_sha256": URDF_SHA256,
                "warmed_up": True, "image_size": list(IMAGE_SIZE)}

    def slow_and_fast(self, *_):
        with self.lock:
            chunk_id = self.next_id
            type(self).next_id += 1
        return chunk_id, _actions()

    def fast(self, f6, deformation, *, expected_chunk_id):
        with self.lock:
            type(self).fast_calls.append(expected_chunk_id)
        return expected_chunk_id, _actions(0.2)


def _inputs():
    image = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
    f6 = np.zeros((16, 10, 6), dtype=np.float32)
    deform = np.zeros((10, 240, 240), dtype=np.uint8)
    return image, image, image, "pick tomato", f6, deform


def test_rtc_refines_active_chunk_and_freezes_fast_updates_for_next_slow():
    FakeClient.next_id = 1
    FakeClient.fast_calls = []
    with TrexRTCController(client_factory=FakeClient) as rtc:
        assert rtc.start(_measured(), *_inputs(), timeout=2) == 1
        assert rtc.next_action(_measured())[1] == 0
        assert rtc.request_refinement(np.zeros((16, 10, 6), dtype=np.float32),
                                      np.zeros((10, 240, 240), dtype=np.uint8))
        # Finish the fast RPC before asking for the next visual chunk.
        rtc._fast_future.result(timeout=2)
        chunk_id, index, refined = rtc.next_action(_measured())
        assert (chunk_id, index) == (1, 1)
        np.testing.assert_allclose(refined[7:29], 0.2)

        assert rtc.request_next_chunk(*_inputs())
        assert not rtc.request_refinement(np.zeros((16, 10, 6), dtype=np.float32),
                                          np.zeros((10, 240, 240), dtype=np.uint8))
        while rtc._session.next_index < 16:
            rtc.next_action(_measured())
        latest_measured = _measured()
        latest_measured[0] = 0.01
        chunk_id, index, rebased = rtc.next_action(latest_measured, wait_timeout=2)
        assert (chunk_id, index) == (2, 0)
        assert abs(rebased[0] - 0.01) < 1e-4
    assert FakeClient.fast_calls == [1]
