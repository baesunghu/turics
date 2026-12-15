"""Pick the one cup whose colour differs from the others.

For every detected cup the central part of the box is converted to HSV and
summarised as a colour vector (circular hue mean weighted by saturation, plus
mean saturation / value).  Low-saturation pixels (white / grey / black /
specular highlights) carry no hue and are down-weighted.

Two modes
  * target colour known  (TARGET_HSV set)  -> closest cup to that colour
  * unknown              (TARGET_HSV None) -> cup farthest from the median
                                              colour of all cups (outlier)
Optional (learn_frames > 0, off by default): once the odd cup has been found clearly (>=3 cups) for
`learn_frames` consecutive frames, its colour is memorised and used like a
known target, so tracking still works when only 1-2 cups are visible.
A temporal term keeps the choice stable: the cup near the previous target gets
a bonus, so lighting flicker does not make the target jump.
"""
import math

import cv2
import numpy as np


def cup_color(hsv, xyxy, shrink=0.25, s_min=40, v_min=40):
    """Return (hue_deg or None, sat 0..1, val 0..1) for the inner box region."""
    x1, y1, x2, y2 = xyxy
    dx, dy = int((x2 - x1) * shrink), int((y2 - y1) * shrink)
    roi = hsv[max(0, y1 + dy):max(0, y2 - dy), max(0, x1 + dx):max(0, x2 - dx)]
    if roi.size == 0:
        return None, 0.0, 0.0
    roi = roi.reshape(-1, 3).astype(np.float32)
    h = roi[:, 0] * (2 * math.pi / 180.0)  # OpenCV hue 0..179
    s = roi[:, 1] / 255.0
    v = roi[:, 2] / 255.0
    w = s * ((roi[:, 1] >= s_min) & (roi[:, 2] >= v_min))
    sat, val = float(s.mean()), float(v.mean())
    if w.sum() < 1e-3:
        return None, sat, val
    hue = math.degrees(math.atan2((w * np.sin(h)).sum(), (w * np.cos(h)).sum())) % 360
    return hue, sat, val


def _feature(c):
    """Embed colour in a plane where hue is an angle and saturation a radius,
    plus brightness, so achromatic and chromatic cups are comparable."""
    hue, sat, val = c
    if hue is None:
        return np.array([0.0, 0.0, val * 0.5])
    r = math.radians(hue)
    return np.array([sat * math.cos(r), sat * math.sin(r), val * 0.5])


class OddCupSelector:
    def __init__(self, target_hsv=None, min_margin=0.08, stick_px=40.0,
                 stick_bonus=0.06, learn_frames=0, learn_rate=0.05):
        """target_hsv: (hue_deg 0..360, sat 0..1, val 0..1) or None."""
        self.target = _feature(target_hsv) if target_hsv is not None else None
        self.min_margin = min_margin
        self.stick_px = stick_px
        self.stick_bonus = stick_bonus
        self.prev = None  # previous target centre
        self.learn_frames = learn_frames
        self.learn_rate = learn_rate
        self.fixed_target = target_hsv is not None
        self._streak = 0
        self._acc = None

    def select(self, frame_bgr, dets):
        """Return (det or None, list of per-det scores). Adds det['color']."""
        if not dets:
            self.prev = None
            return None, []
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        feats = []
        for d in dets:
            d["color"] = cup_color(hsv, d["xyxy"])
            feats.append(_feature(d["color"]))
        feats = np.array(feats)

        learned = self.target is not None and not self.fixed_target
        if self.target is not None and (self.fixed_target or len(dets) < 3):
            score = -np.linalg.norm(feats - self.target, axis=1)  # closer = better
        elif len(dets) >= 3:
            score = np.linalg.norm(feats - np.median(feats, 0), axis=1)
        elif len(dets) == 2:
            # cannot tell which of two is "odd" without a reference: prefer the
            # more saturated one, and rely on tracking for continuity
            score = feats[:, 0] ** 2 + feats[:, 1] ** 2
            score = np.sqrt(score)
        else:
            score = np.array([0.0]) if self.prev is not None else np.array([1.0])

        if self.prev is not None:
            px, py = self.prev
            for i, d in enumerate(dets):
                cx, cy = d["center"]
                if math.hypot(cx - px, cy - py) < self.stick_px:
                    score[i] += self.stick_bonus

        order = np.argsort(-score)
        best = int(order[0])
        outlier = not self.fixed_target and len(dets) >= 3
        if outlier:
            clear = score[best] - score[order[1]] >= self.min_margin
            if not clear and self.prev is None:
                self._streak = 0
                return None, score.tolist()
            if clear:
                self._learn(feats[best])
        elif self.target is not None and -score[best] > (0.5 if not learned else 0.25):  # nothing near target colour
            self.prev = None
            return None, score.tolist()
        self.prev = dets[best]["center"]
        return dets[best], score.tolist()

    def _learn(self, f):
        """Memorise the odd cup's colour after a stable streak, then track it."""
        if not self.learn_frames:  # 0 = decide per frame only, no memory
            return
        self._streak += 1
        self._acc = f if self._acc is None else 0.8 * self._acc + 0.2 * f
        if self._streak >= self.learn_frames:
            self.target = self._acc.copy() if self.target is None else \
                (1 - self.learn_rate) * self.target + self.learn_rate * f

    def reset(self):
        """Forget the learned colour (e.g. when the cups are swapped)."""
        if not self.fixed_target:
            self.target = None
        self._streak, self._acc, self.prev = 0, None, None
