"""Asynchronous action-chunk coordinator for the T-Rex 16x62 policy.

This module deliberately stops at the deployment boundary: it schedules model
requests and emits checked 58D joint targets, but does not talk to robot SDKs.
The model server has one cascaded tactile cache, so all RPCs share one worker
and tactile updates are frozen as soon as the next visual prediction starts.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
import threading
import time

import numpy as np

from .actions import TrexActionDecoder
from .client import TrexClient
from .contract import ACTION_HORIZON, IMAGE_SIZE, STATE_DIM
from .kinematics import IKError
from .session import TrexChunkSession

ARM_INDICES = np.r_[0:7, 29:36]


class InferencePending(RuntimeError):
    """The current chunk ended before the asynchronous prediction was ready."""


class TrexRTCController:
    """Serialize slow/fast model RPCs while actions are consumed independently.

    ``start`` waits for the first prediction. Later visual predictions are
    submitted with ``request_next_chunk`` and run on a background worker while
    the current 16-row chunk is consumed. ``next_action`` activates a ready
    chunk only after the current one is exhausted, rebasing its relative arm
    actions on the latest measured 58D state and checking the boundary jump.
    """

    def __init__(self, *, client_factory=TrexClient, decoder=None,
                 max_refinement_age_ns=200_000_000):
        self._client_factory = client_factory
        self.decoder = decoder or TrexActionDecoder()
        self.max_refinement_age_ns = int(max_refinement_age_ns)
        if self.max_refinement_age_ns <= 0:
            raise ValueError("Maximum tactile refinement age must be positive")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trex-rtc")
        self._lock = threading.RLock()
        self._session: TrexChunkSession | None = None
        self._fast_future: Future | None = None
        self._fast_meta: tuple[int, int] | None = None
        self._next_future: Future | None = None
        self._last_emitted: np.ndarray | None = None
        self._closed = False

    @staticmethod
    def _copy_observation(head, wrist_right, wrist_left, prompt, f6, deformation):
        images = []
        for name, image in (("head", head), ("right wrist", wrist_right),
                            ("left wrist", wrist_left)):
            value = np.asarray(image)
            if value.shape != (IMAGE_SIZE[1], IMAGE_SIZE[0], 3) or value.dtype != np.uint8:
                raise ValueError(f"{name} image must be {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} uint8 RGB")
            images.append(value.copy())
        history = np.asarray(f6, dtype=np.float32)
        deform = np.asarray(deformation)
        if history.shape != (16, 10, 6) or not np.isfinite(history).all():
            raise ValueError("T-Rex RTC requires finite F6 history [16,10,6]")
        if deform.shape != (10, 240, 240) or not np.isfinite(deform).all():
            raise ValueError("T-Rex RTC requires finite deformation images [10,240,240]")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("T-Rex task prompt is required")
        return (*images, prompt, history.copy(), deform.copy())

    @staticmethod
    def _copy_tactile(f6, deformation):
        history = np.asarray(f6, dtype=np.float32)
        deform = np.asarray(deformation)
        if history.shape != (16, 10, 6) or not np.isfinite(history).all():
            raise ValueError("T-Rex RTC requires finite F6 history [16,10,6]")
        if deform.shape != (10, 240, 240) or not np.isfinite(deform).all():
            raise ValueError("T-Rex RTC requires finite deformation images [10,240,240]")
        return history.copy(), deform.copy()

    def _slow_rpc(self, observation):
        head, right, left, prompt, f6, deform = observation
        with self._client_factory() as client:
            hello = client.hello()
            if hello.get("action_shape") != [ACTION_HORIZON, 62]:
                raise ValueError("T-Rex server handshake does not match 16x62")
            chunk_id, actions = client.slow_and_fast(head, right, left, prompt, f6, deform)
        return int(chunk_id), np.asarray(actions, dtype=np.float32).copy()

    def _fast_rpc(self, chunk_id, f6, deform):
        with self._client_factory() as client:
            return client.fast(f6, deform, expected_chunk_id=chunk_id)

    @staticmethod
    def _validate_state(measured_state):
        measured = np.asarray(measured_state, dtype=np.float64)
        if measured.shape != (STATE_DIM,) or not np.isfinite(measured).all():
            raise ValueError("T-Rex RTC needs a finite measured 58D state")
        return measured.copy()

    def start(self, measured_state, head, wrist_right, wrist_left, prompt, f6, deformation,
              *, timeout=None):
        """Run the initial slow+fast prediction and create the first session."""
        with self._lock:
            self._ensure_open()
            if self._session is not None:
                raise RuntimeError("T-Rex RTC has already started")
            measured = self._validate_state(measured_state)
            observation = self._copy_observation(
                head, wrist_right, wrist_left, prompt, f6, deformation)
            future = self._executor.submit(self._slow_rpc, observation)
        chunk_id, actions = future.result(timeout=timeout)
        session = TrexChunkSession(
            chunk_id, measured, actions, decoder=self.decoder,
            max_refinement_age_ns=self.max_refinement_age_ns)
        with self._lock:
            self._session = session
        return chunk_id

    def request_refinement(self, f6, deformation, *, sampled_monotonic_ns=None) -> bool:
        """Queue one tactile-only update for the active chunk, if eligible.

        Calls are coalesced while a fast request is pending. The caller should
        supply the sample timestamp returned by ``TactileHistory.snapshot``.
        """
        history, deform = self._copy_tactile(f6, deformation)
        sampled = time.monotonic_ns() if sampled_monotonic_ns is None else int(sampled_monotonic_ns)
        with self._lock:
            self._ensure_started()
            if self._next_future is not None:
                return False
            if self._fast_future is not None:
                if not self._fast_future.done():
                    return False
                self._apply_fast_locked()
            session = self._session
            if session is None or session.next_index >= ACTION_HORIZON:
                return False
            chunk_id = session.chunk_id
            self._fast_meta = (chunk_id, sampled)
            self._fast_future = self._executor.submit(self._fast_rpc, chunk_id, history, deform)
            return True

    def request_next_chunk(self, head, wrist_right, wrist_left, prompt, f6, deformation) -> bool:
        """Start the next visual inference in the background.

        Once submitted, fast updates for the current chunk are frozen because
        the server has a single cached tactile/visual snapshot.
        """
        observation = self._copy_observation(head, wrist_right, wrist_left,
                                             prompt, f6, deformation)
        with self._lock:
            self._ensure_started()
            if self._next_future is not None:
                return False
            self._next_future = self._executor.submit(self._slow_rpc, observation)
            return True

    def next_action(self, measured_state, *, wait_timeout=0.0) -> tuple[int, int, np.ndarray]:
        """Return ``(chunk_id, row_index, 58D target)`` for the next control tick.

        If the current chunk is exhausted and the next inference is still
        running, raise ``InferencePending``. An actuator loop should hold its
        last accepted command and apply its own timeout/stop policy.
        """
        measured = self._validate_state(measured_state)
        with self._lock:
            self._ensure_started()
            self._apply_fast_locked()
            session = self._session
            if session is None:
                raise RuntimeError("T-Rex RTC has no active action chunk")
            if session.next_index >= ACTION_HORIZON:
                self._activate_next_locked(measured, wait_timeout)
                session = self._session
            index, target = session.next_action()
            if self._last_emitted is not None and index == 0:
                jump = np.max(np.abs(target[ARM_INDICES] - self._last_emitted[ARM_INDICES]))
                if jump > self.decoder.max_joint_jump_rad:
                    raise IKError(f"T-Rex RTC chunk boundary jump too large: {jump:.4f} rad")
            self._last_emitted = target.copy()
            return session.chunk_id, index, target

    def _apply_fast_locked(self):
        future = self._fast_future
        if future is None or not future.done():
            return
        meta = self._fast_meta
        self._fast_future = None
        self._fast_meta = None
        chunk_id, actions = future.result()
        if (meta is None or self._session is None or chunk_id != meta[0]
                or self._session.next_index >= ACTION_HORIZON):
            return
        self._session.refine(chunk_id, actions, sampled_monotonic_ns=meta[1])

    def _activate_next_locked(self, measured, wait_timeout):
        future = self._next_future
        if future is None:
            raise InferencePending("T-Rex chunk ended without a queued next prediction")
        try:
            chunk_id, actions = future.result(timeout=max(0.0, float(wait_timeout)))
        except TimeoutError as error:
            raise InferencePending("Next T-Rex prediction is still running") from error
        old_last = self._last_emitted
        next_session = TrexChunkSession(
            chunk_id, measured, actions, decoder=self.decoder,
            max_refinement_age_ns=self.max_refinement_age_ns)
        first = next_session.joint_actions[0]
        if old_last is not None:
            jump = np.max(np.abs(first[ARM_INDICES] - old_last[ARM_INDICES]))
            if jump > self.decoder.max_joint_jump_rad:
                self._next_future = None
                raise IKError(f"T-Rex RTC chunk boundary jump too large: {jump:.4f} rad")
        self._next_future = None
        self._session = next_session

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("T-Rex RTC controller is closed")

    def _ensure_started(self):
        self._ensure_open()
        if self._session is None:
            raise RuntimeError("Call start() before using T-Rex RTC")

    def close(self, *, wait=True):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=not wait)

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *_):
        self.close()
