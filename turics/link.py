"""Launcher control functions (pan / tilt / fire) on top of the line protocol.

  turics/protocol.py   message formats (the table the Arduino must implement)
  turics/transport.py  how lines are carried (serial, or dummy without Arduino)
  this file            what the rest of the code calls

Movement API (angles in degrees, pan: right +, tilt: up +)
  scan(tilt)                 start one continuous 360 turn at this tilt
  goto(az, el)               move to absolute pan / tilt and hold
  goto_wait(az, el, timeout) goto, then wait for the Arduino's "D" (True/False)
  move_by(dpan, dtilt)       relative move (fine aiming)
  halt()                     stop all motion
  pose() / pose_at(t)        current / past (pan, tilt)
Other
  measure()                  ultrasonic distance in metres (median), or None
  fire(rpm)                  spin wheels to rpm and feed one ball
  target(ax, ay) / no_target()   fixed-mode per-frame report

Without pose feedback ("P" lines, e.g. dummy transport) the pose is estimated:
during a scan pan = speed * elapsed time, otherwise the last commanded angles.
"""
import bisect
import threading
import time
from collections import deque

from turics import protocol as proto
from turics.transport import open_transport


class LauncherLink:
    def __init__(self, transport, scan_deg_per_s=60.0):
        """transport: a turics.transport.Transport, or a port string ("/dev/ttyACM0", "dummy")."""
        if isinstance(transport, str) or transport is None:
            transport = open_transport(transport)
        self.t = transport
        self.scan_speed = scan_deg_per_s
        self.hist = deque(maxlen=512)   # (t, pan, tilt) from "P" lines
        self.cmd_pan, self.cmd_tilt = 0.0, 0.0
        self.arrived = threading.Event()
        self.range_evt = threading.Event()
        self.range_cm = None
        self.lock = threading.Lock()
        self._scan_t0 = None
        self._scan_pan0 = 0.0
        self.has_feedback = False
        self._running = True
        threading.Thread(target=self._reader, daemon=True).start()

    @property
    def connected(self):
        return self.t.connected

    # ---------- receive ----------
    def _reader(self):
        while self._running:
            line = self.t.read_line()
            if not line:
                continue
            msg = proto.parse(line)
            if msg is None:
                continue
            if msg[0] == "pose":
                pan, tilt = msg[1], (msg[2] if msg[2] is not None else self.cmd_tilt)
                with self.lock:
                    self.hist.append((time.monotonic(), pan, tilt))
                self.has_feedback = True
            elif msg[0] == "done":
                self.arrived.set()
            elif msg[0] == "range":
                self.range_cm = msg[1]
                self.range_evt.set()

    def _estimate(self, t):
        if self._scan_t0 is None:
            return self.cmd_pan, self.cmd_tilt
        return (self._scan_pan0 + (t - self._scan_t0) * self.scan_speed) % 360.0, self.cmd_tilt

    def pose_at(self, t):
        """(pan, tilt) at monotonic time t, interpolated from feedback or estimated."""
        with self.lock:
            h = list(self.hist)
        if not h:
            return self._estimate(t)
        ts = [x[0] for x in h]
        i = bisect.bisect_left(ts, t)
        if i <= 0:
            return h[0][1], h[0][2]
        if i >= len(h):
            return h[-1][1], h[-1][2]
        (t0, p0, q0), (t1, p1, q1) = h[i - 1], h[i]
        k = (t - t0) / max(t1 - t0, 1e-6)
        dp = (p1 - p0 + 180.0) % 360.0 - 180.0
        return (p0 + dp * k) % 360.0, q0 + (q1 - q0) * k

    def pose(self):
        return self.pose_at(time.monotonic())

    # ---------- movement ----------
    def _send(self, line):
        self.t.write_line(line)

    def scan(self, tilt=0.0):
        self._scan_pan0 = self.pose()[0]
        self.cmd_tilt = tilt
        self._scan_t0 = time.monotonic()
        self._send(proto.scan(tilt))

    def goto(self, az, el):
        self._scan_t0 = None
        self.arrived.clear()
        self.cmd_pan, self.cmd_tilt = az % 360.0, el
        self._send(proto.goto(az, el))

    def goto_wait(self, az, el, timeout=3.0):
        """goto and block until "D". Returns False on timeout (always False without feedback)."""
        self.goto(az, el)
        return self.arrived.wait(timeout)

    def move_by(self, dpan, dtilt):
        self._scan_t0 = None
        self.cmd_pan = (self.cmd_pan + dpan) % 360.0
        self.cmd_tilt += dtilt
        self._send(proto.move_by(dpan, dtilt))

    adjust = move_by  # old name

    def halt(self):
        if self._scan_t0 is not None:
            self.cmd_pan = self.pose()[0]
        self._scan_t0 = None
        self._send(proto.halt())

    # ---------- other ----------
    def measure(self, samples=5, timeout=1.0):
        """Median of several ultrasonic readings in metres, or None."""
        vals = []
        for _ in range(samples):
            self.range_evt.clear()
            self._send(proto.ping())
            if self.range_evt.wait(timeout / samples) and self.range_cm and self.range_cm > 0:
                vals.append(self.range_cm / 100.0)
        if not vals:
            return None
        vals.sort()
        return vals[len(vals) // 2]

    def fire(self, rpm):
        self._send(proto.fire(rpm))

    def target(self, ax, ay):
        self._send(proto.target(ax, ay))

    def no_target(self):
        self._send(proto.no_target())

    def close(self):
        self.halt()
        self._running = False
        self.t.close()
