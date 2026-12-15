"""Scan-then-aim logic for a 360-degree ping-pong launcher.

1. SCAN : the base rotates once per tilt row (several rows when the cups
          span more than the camera's vertical field of view). Every
          detection is converted to world azimuth / elevation
          (pan/tilt at capture time + angle inside the image) and merged
          into a "cup" cluster (same cup seen in many frames / rows).
2. PICK : after a full turn, the cluster whose colour differs most from the
          other clusters is the target (decided from that turn only).
3. AIM  : the base goes to the target azimuth, then fine-aims on the live
          image: the detection closest in colour to the picked cup and near
          the image centre is used until the error is below tolerance.
4. FIRE

Pure logic (no camera / serial) so it can be tested off the Pi.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .color_select import _feature


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


@dataclass
class CupTrack:
    az: float                     # world azimuth (deg)
    el: float                     # elevation (deg)
    feats: list = field(default_factory=list)
    hits: int = 0
    width_deg: float = 0.0

    def add(self, az, el, feat, width_deg):
        n = self.hits
        # circular running mean of azimuth
        self.az = (self.az + wrap180(az - self.az) / (n + 1)) % 360.0
        self.el = (self.el * n + el) / (n + 1)
        self.width_deg = (self.width_deg * n + width_deg) / (n + 1)
        self.feats.append(feat)
        self.hits = n + 1

    @property
    def feature(self):
        return np.median(np.array(self.feats), 0)


class Scanner:
    def __init__(self, merge_deg=None, min_hits=3, min_margin=0.08):
        """merge_deg: max azimuth gap to treat two sightings as the same cup
        (default: 60% of the cup's apparent width)."""
        self.merge_deg = merge_deg
        self.min_hits = min_hits
        self.min_margin = min_margin
        self.tracks = []
        self.start_pan = None
        self.travel = 0.0
        self._last_pan = None

    def reset(self):
        self.__init__(self.merge_deg, self.min_hits, self.min_margin)

    def new_row(self):
        """Call when the tilt row changes: rotation is counted per row."""
        self.travel = 0.0
        self._last_pan = None

    def update(self, pan_deg, dets, angles_fn, deg_per_px, tilt_deg=0.0):
        """pan_deg / tilt_deg: launcher angles at the frame's capture time.
        dets: detections with 'center', 'xyxy', 'color'.
        Returns accumulated rotation (deg) so the caller knows when 360 is done."""
        if self._last_pan is None:
            self._last_pan = pan_deg
            if self.start_pan is None:
                self.start_pan = pan_deg
        self.travel += abs(wrap180(pan_deg - self._last_pan))
        self._last_pan = pan_deg

        for d in dets:
            ax, ay = angles_fn(*d["center"])
            az = (pan_deg + ax) % 360.0
            el = tilt_deg + ay
            w_deg = (d["xyxy"][2] - d["xyxy"][0]) * deg_per_px
            gate = self.merge_deg if self.merge_deg is not None else max(2.0, 0.6 * w_deg)
            feat = _feature(d["color"])
            best, best_gap = None, gate
            for t in self.tracks:
                gap = math.hypot(wrap180(az - t.az), el - t.el)
                if gap < best_gap:
                    best, best_gap = t, gap
            if best is None:
                best = CupTrack(az, el)
                self.tracks.append(best)
            best.add(az, el, feat, w_deg)
        return self.travel

    def cups(self):
        return sorted((t for t in self.tracks if t.hits >= self.min_hits), key=lambda t: t.az)

    def pick(self):
        """Return (target CupTrack or None, reason)."""
        cups = self.cups()
        if not cups:
            return None, "no cups"
        if len(cups) == 1:
            return cups[0], "only one cup"
        f = np.array([c.feature for c in cups])
        if len(cups) == 2:
            sat = np.hypot(f[:, 0], f[:, 1])
            return cups[int(sat.argmax())], "two cups: more saturated"
        score = np.linalg.norm(f - np.median(f, 0), axis=1)
        order = np.argsort(-score)
        if score[order[0]] - score[order[1]] < self.min_margin:
            return None, "no cup stands out"
        return cups[int(order[0])], "odd colour"


def fine_aim(dets, target_feat, angles_fn, max_color_dist=0.35):
    """Pick the live detection matching the target colour, closest to centre.
    Returns (ax, ay) error in degrees, or None."""
    best, best_cost = None, math.inf
    for d in dets:
        cdist = float(np.linalg.norm(_feature(d["color"]) - target_feat))
        if cdist > max_color_dist:
            continue
        ax, ay = angles_fn(*d["center"])
        cost = cdist * 10 + math.hypot(ax, ay) / 10
        if cost < best_cost:
            best, best_cost = (ax, ay), cost
    return best
