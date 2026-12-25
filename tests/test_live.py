"""The live app's decisions: when the model is asked, which stretch of time it reads, when an answer counts."""
from __future__ import annotations

import numpy as np

from isl.config import N_HAND
from isl.live import Live

SHOULDERS = 0.2                           # their distance, as a share of the frame


def frame(rng, up: float = 0.0, hand: bool = True):
    """One camera frame of a person whose right wrist is `up` shoulder widths above its resting place."""
    pose = np.zeros((33, 4), np.float32)
    pose[11, :2], pose[12, :2] = [0.4, 0.45], [0.4 + SHOULDERS, 0.45]
    pose[15, :2], pose[16, :2] = [0.4, 0.8], [0.6, 0.8 - up * SHOULDERS]
    pose[:, :2] += rng.normal(0, 0.002, (33, 2))      # nobody, and no tracker, is perfectly still
    right = np.tile(pose[16, :3], (N_HAND, 1)) + rng.normal(0, 0.02, (N_HAND, 3)).astype(np.float32)
    return pose, np.zeros((N_HAND, 3), np.float32), right * hand, np.array([0, hand], np.float32)


def play(live, ups, fps=30, hand=True):
    rng = np.random.default_rng(0)
    return [w for i, up in enumerate(ups) if (w := live.step(i / fps, frame(rng, up, hand)))]


def test_the_model_is_not_asked_while_nobody_signs():
    def ask(feats):
        raise AssertionError("asked")

    play(Live(ask), np.zeros(180))                                       # sitting still, hands in view
    glitch = np.zeros(180)
    glitch[::40] = 2.0
    play(Live(ask), glitch)                                              # single frames with a wrist put elsewhere
    play(Live(ask), np.sin(np.arange(180) / 5), hand=False)              # moving, but no hand in the picture


def test_a_word_counts_once_after_three_agreeing_answers():
    answers = ["way", "way", "tea", "tea", "tea", "tea", ("tea", 0.3), "tea", "tea", "tea", "go", "go", "it", "go", "go", "go",
               "still", "still", "still", "still"]
    script = iter([a if isinstance(a, tuple) else (a, 0.9) for a in answers])
    live = Live(lambda feats: next(script, ("it", 0.0)), window=1.0)
    signing = 1 + np.sin(np.arange(30 * 6) / 5)
    # "way" and the first "go", twice each, are the movement between signs; a held "tea" is one word, not two;
    # "still" is what the model calls someone who isn't signing
    assert play(live, signing) == ["tea", "go"] == live.sentence
    assert live.word is None and live.conf == 0.0                        # and the window shows no word


def test_a_slow_computer_reads_the_same_seconds():
    for fps in (30, 12):
        lengths = []
        live = Live(lambda feats: lengths.append(len(feats)) or ("tea", 0.0))
        play(live, 1 + np.sin(np.arange(fps * 8) / fps * 6), fps)
        assert all(abs(n / fps - 3.0) < 0.1 for n in lengths), (fps, lengths)
        assert 20 <= len(lengths) <= 26                                  # five seconds of asking, every 0.2 s
