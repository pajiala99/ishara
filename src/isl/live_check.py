"""Does the live app say what was signed, and nothing else?

    python -m isl.live_check                  # 24 + 24 sentences, about 3 minutes
    python -m isl.live_check --sentences 6

Held-out clips are joined into sentences with a rest of 0.8 to 2.5 seconds before every sign (the clip's
first frames, played back and forth) and go frame by frame through MediaPipe, the model and isl.live, as the
camera's frames do in isl.realtime. The same frames also go through an app that asks the model all the time and
takes "still" for a word, which shows what those checks are worth. Needs the videos and their cached landmarks.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import ARTIFACTS
from .live import Live

SIGNERS = {"one signer (Kaggle)": 3, "several signers (INCLUDE)": 5}      # signs per sentence: Kaggle clips are longer


class AlwaysAsks(Live):
    signing, rest = staticmethod(lambda feats: True), None


def right_words(said: list[str], signed: list[str]) -> int:
    """Words that were signed, in the order they were signed (longest common subsequence)."""
    best = [0] * (len(signed) + 1)
    for s in said:
        row = [0]
        for j, w in enumerate(signed, 1):
            row.append(best[j - 1] + 1 if s == w else max(best[j], row[-1]))
        best = row
    return best[-1]


def sentence(job: tuple[str, int]) -> dict:
    signers, seed = job
    import cv2
    import torch

    from .demo import fit, video_for
    from .features import resample, with_deltas
    from .keypoints import LandmarkExtractor
    from .shipped import held_out, load_model

    torch.set_num_threads(1)
    model, classes, state = load_model()
    rng = np.random.default_rng(seed)
    clips = [s for s in held_out(state) if ("include" in s.path.parts) == ("INCLUDE" in signers)]
    clips = [clips[i] for i in rng.permutation(len(clips))]

    def ask(feats):
        with torch.no_grad():
            prob = model(torch.from_numpy(with_deltas(resample(feats, 64)))[None]).softmax(-1)[0].numpy()
        return classes[int(prob.argmax())], float(prob.max())

    apps = {"app": Live(ask, 16 / 9), "always asks": AlwaysAsks(ask, 16 / 9)}
    signed, t = [], 0.0
    with LandmarkExtractor() as ex:
        for s in clips:
            path = video_for(s.path)
            if path is None:
                continue
            cap, frames = cv2.VideoCapture(str(path)), []
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            while (got := cap.read())[0]:
                frames.append(cv2.cvtColor(fit(got[1], 1280, 720), cv2.COLOR_BGR2RGB))    # one camera, one frame size
            cap.release()
            back_and_forth = (frames[:8] + frames[:8][::-1]) * 12
            for rgb in back_and_forth[:int(rng.uniform(0.8, 2.5) * fps)][::-1] + frames:
                t += 1 / fps
                landmarks = ex._frame(rgb, int(t * 1000))
                for app in apps.values():
                    app.step(t, landmarks)
            signed.append(s.label)
            if len(signed) == SIGNERS[signers]:
                break
    if len(signed) < SIGNERS[signers]:
        raise SystemExit("the videos of the held-out clips are not on this computer (see the README)")
    return {"signers": signers, "signed": signed, **{name: app.sentence for name, app in apps.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentences", type=int, default=24, help="sentences per dataset")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    jobs = [(signers, seed) for signers in SIGNERS for seed in range(a.sentences)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(sentence, jobs))

    summary = {}
    for signers in SIGNERS:
        mine = [r for r in rows if r["signers"] == signers]
        signs = sum(len(r["signed"]) for r in mine)
        summary[signers] = {"sentences": len(mine), "signs": signs}
        for name in ("app", "always asks"):
            right = sum(right_words(r[name], r["signed"]) for r in mine)
            extra = Counter(w for r in mine for w in (Counter(r[name]) - Counter(r["signed"])).elements())
            summary[signers][name] = {"right": right, "extra": sum(len(r[name]) for r in mine) - right,
                                      "most_often": extra.most_common(1)}
            print(f"{signers:<27} {name:<12} right {right} of {signs} ({100 * right / signs:.0f}%), "
                  f"extra words {summary[signers][name]['extra']}, most often {extra.most_common(1)}")
    if a.sentences >= 24:
        (ARTIFACTS / "live_check.json").write_text(json.dumps({"summary": summary, "sentences": rows}, indent=1) + "\n")
        print("wrote artifacts/live_check.json")


if __name__ == "__main__":
    main()
