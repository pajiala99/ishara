"""The live app between the camera and the sentence: which stretch of time the model reads, when it is
asked at all, and when its answer counts as a word. No camera, MediaPipe or window in here, so the tests
and `isl.live_check` run exactly the code the app runs.

The model always answers with one of its words, also when nobody is signing. So it is asked only when a hand
is in view and a wrist has moved. And its word "still" is no sign: the dataset's ten clips of it show someone
standing with the hands down, so that answer means that nobody is signing.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .config import POSE_IDX
from .features import build_frame_features

WINDOW_S = 3.0       # seconds the model reads at a time
EVERY_S = 0.2        # seconds between two answers
THRESHOLD = 0.60     # softmax confidence an answer needs
HOLD = 3             # agreeing answers in a row that make a word
HAND_SHARE = 0.10    # share of the frames that must show a hand
TRAVEL = 0.30        # shoulder widths a wrist must have moved
REST = "still"       # the model's word for someone who isn't signing

WRISTS = [POSE_IDX.index(i) * 3 + xy for i in (15, 16) for xy in (0, 1)]


def signing(feats: np.ndarray) -> bool:
    """Is someone signing in these frames (build_frame_features rows), or only sitting there?"""
    if (feats[:, -2:].max(axis=1) > 0).mean() < HAND_SHARE:
        return False
    wrists = feats[:, WRISTS].reshape(len(feats), 2, 2)
    away = np.linalg.norm(wrists - np.median(wrists, axis=0), axis=-1)
    # a tenth of the frames must be that far out: one frame with a badly placed wrist is not a movement
    return bool(np.quantile(away, 0.9, axis=0).max() >= TRAVEL)


class Live:
    """Feed it every frame's landmarks with the time they were filmed at; it keeps the sentence.

    ask(features) -> (word, confidence) is the model. Everything here goes by the clock, not by frames, so
    a computer that manages 12 frames a second reads the same three seconds as one that manages 30.
    """

    signing, rest = staticmethod(signing), REST

    def __init__(self, ask, aspect: float | None = None, window: float = WINDOW_S, every: float = EVERY_S,
                 threshold: float = THRESHOLD, hold: int = HOLD):
        self.ask, self.aspect = ask, aspect
        self.window, self.every, self.threshold, self.hold = window, every, threshold, hold
        self.frames: deque = deque()
        self.first = self.asked = None
        self.sentence: list[str] = []
        self.word, self.conf, self.streak = None, 0.0, 0

    def step(self, t: float, landmarks) -> str | None:
        """Take one frame (pose, left, right, mask) filmed at `t` seconds; return a word that just counted."""
        if self.first is None:
            self.first = t
        self.frames.append((t, landmarks))
        while t - self.frames[0][0] > self.window:
            self.frames.popleft()
        if t - self.first < self.window or (self.asked is not None and t - self.asked < self.every):
            return None
        self.asked = t

        feats = build_frame_features(*(np.stack(part) for part in zip(*(f for _, f in self.frames))), self.aspect)
        word, self.conf = self.ask(feats) if self.signing(feats) else (None, 0.0)
        if word == self.rest:
            self.conf = 0.0
        if self.conf < self.threshold:
            self.word, self.streak = None, 0
            return None
        self.streak = self.streak + 1 if word == self.word else 1
        self.word = word
        # `hold` agreeing answers in a row stop the movement between two signs from becoming a word,
        # and a sign that is still being held isn't added again
        if self.streak == self.hold and self.sentence[-1:] != [word]:
            self.sentence.append(word)
            return word
        return None
