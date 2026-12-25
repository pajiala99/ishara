"""Live demo: webcam -> landmarks -> sliding-window prediction -> text + speech.

    python -m isl.realtime --speak                                 # the 315-word Transformer
    python -m isl.realtime --ckpt models/bilstm_orig.pt --speak   # the original 61-word BiLSTM

Recognised words are spoken as they are confirmed and appended to a sentence line at
the bottom of the window, so a sequence of signs builds a sentence you can replay.

Keys:  space = speak the whole sentence   c = clear it   m = mute/unmute   q = quit
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch

from .config import TrainConfig
from .features import resample, with_deltas
from .keypoints import LandmarkExtractor
from .live import EVERY_S, HOLD, THRESHOLD, WINDOW_S, Live
from .shipped import SHIPPED, aspect_of, load_model
from .speech import Speaker
from .train import device_auto

WIN = "ISL recognition"


def draw(frame, label, conf, threshold, sentence, muted, voice):
    h, w = frame.shape[:2]
    live = conf >= threshold
    colour = (20, 160, 120) if live else (130, 130, 130)

    cv2.rectangle(frame, (0, 0), (w, 78), (25, 30, 40), -1)
    cv2.putText(frame, label.replace("_", " ").upper(), (20, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 3)
    cv2.putText(frame, f"{conf*100:5.1f}%", (w - 150, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    # confidence bar: shows how close the current guess is to the speaking threshold
    cv2.rectangle(frame, (20, 62), (w - 160, 68), (60, 65, 80), -1)
    cv2.rectangle(frame, (20, 62), (20 + int((w - 180) * min(conf, 1.0)), 68), colour, -1)
    gate = 20 + int((w - 180) * threshold)
    cv2.line(frame, (gate, 58), (gate, 72), (240, 200, 60), 2)

    cv2.rectangle(frame, (0, h - 86), (w, h), (25, 30, 40), -1)
    text = " ".join(x.replace("_", " ") for x in sentence) or "(sign to build a sentence)"
    if len(text) > 58:
        text = "..." + text[-55:]
    cv2.putText(frame, text, (20, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2)
    status = f"voice: {'MUTED' if muted else voice}   space speak   c clear   m mute   q quit"
    cv2.putText(frame, status, (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=SHIPPED)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--window", type=float, default=WINDOW_S, help="seconds the model reads at a time")
    ap.add_argument("--every", type=float, default=EVERY_S, help="seconds between two predictions")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--hold", type=int, default=HOLD,
                    help="consecutive agreeing predictions before a word is accepted")
    ap.add_argument("--speak", action="store_true", help="start with the voice on")
    ap.add_argument("--voice", default=None, help="macOS voice name (default: Indian English)")
    ap.add_argument("--rate", type=int, default=170)
    args = ap.parse_args()

    cfg, device = TrainConfig(), device_auto()
    model, classes, state = load_model(args.ckpt, device)

    # the voice is always there: without --speak it starts muted, and the m and space keys still work
    speaker = Speaker(voice=args.voice, rate=args.rate)
    print(f"{len(classes)} classes on {device} | speech: {speaker.describe()}{'' if args.speak else ', muted (m turns it on)'}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("cannot open the camera - grant camera access and retry")
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    # the 315-word model reads x in frame-height units, so it needs the camera's frame shape
    aspect = aspect_of(state, cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def ask(feats):
        x = torch.from_numpy(with_deltas(resample(feats, cfg.seq_len)))[None].to(device)
        with torch.no_grad():
            prob = model(x).softmax(-1)[0].cpu().numpy()
        k = int(prob.argmax())
        return classes[k], float(prob[k])

    live = Live(ask, aspect, args.window, args.every, args.threshold, args.hold)
    muted = not args.speak
    start = time.monotonic()

    try:
        with LandmarkExtractor(running_mode="video") as ex:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # landmarks come from the frame as the camera filmed it, like the dataset clips (record.py
                # saves takes unmirrored for the same reason); only the window below shows a mirror image
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t = time.monotonic() - start
                word = live.step(t, ex._frame(rgb, int(t * 1000)))
                if word and not muted:
                    speaker.say(word)

                voice_name = speaker.voice or speaker.backend
                cv2.imshow(WIN, draw(cv2.flip(frame, 1), live.word or "...", live.conf, args.threshold,
                                     live.sentence, muted, voice_name))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    speaker.say_sentence(live.sentence)
                if key == ord("c"):
                    live.sentence.clear()
                if key == ord("m"):
                    muted = not muted
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if live.sentence:
            print("sentence:", " ".join(w.replace("_", " ") for w in live.sentence))
        speaker.close()


if __name__ == "__main__":
    main()
