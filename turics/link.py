"""Serial link to the Arduino that drives the launcher.

[입력] Arduino 스케치에서 아래 명령을 모두 구현해야 함 (각도 부호: 오른쪽 +, 위 +)

Protocol (one ASCII line each, '\\n' terminated)

  Pi -> Arduino
    S,<tilt>          start one scan turn at this tilt: rotate continuously
                      at a constant speed (Pi sends H when the turn is done)
    G,<az>,<el>       go to absolute pan azimuth / tilt (deg) and hold
    A,<dpan>,<dtilt>  relative correction (deg), for fine aiming
    U                 measure ultrasonic distance now
    F,<rpm>           spin BOTH wheels to this rpm (closed loop), wait until
                      both are within ~1% and steady, then feed one ball
    H                 halt

  fixed mode (camera does not move), every frame:
    T,<ax>,<ay>       odd cup's angle from the image centre (deg, +x right, +y up)
    N                 no target in view

  Arduino -> Pi
    P,<pan>,<tilt>    current pan and tilt angles (deg), >= 50 Hz
    D                 arrived at the G target
    R,<cm>            ultrasonic distance (reply to U)

If the Arduino never sends P lines, the pan angle is estimated from time
(constant scan speed SCAN_DEG_PER_S, starting at 0 when S was sent).
"""
import bisect
import threading
import time
from collections import deque

import serial


class LauncherLink:
    def __init__(self, port, baud=115200, scan_deg_per_s=60.0):
        self.scan_speed = scan_deg_per_s
        self.hist = deque(maxlen=512)   # (t, pan, tilt)
        self.cmd_tilt = 0.0
        self.arrived = threading.Event()
        self.range_evt = threading.Event()
        self.range_cm = None
        self.lock = threading.Lock()
        self._scan_t0 = None
        self.has_feedback = False
        try:
            self.ser = serial.Serial(port, baud, timeout=0.05, write_timeout=0.1)
            time.sleep(2)
            threading.Thread(target=self._reader, daemon=True).start()
            print("[Serial] Connected")
        except Exception as e:
            self.ser = None
            print(f"[Serial] Disabled: {e}")

    # ---------- receive ----------
    def _reader(self):
        while True:
            try:
                line = self.ser.readline().decode(errors="ignore").strip()
            except serial.SerialException:
                time.sleep(0.1)
                continue
            if line.startswith("P,"):
                try:
                    v = [float(x) for x in line[2:].split(",")]
                except ValueError:
                    continue
                pan, tilt = v[0], (v[1] if len(v) > 1 else self.cmd_tilt)
                with self.lock:
                    self.hist.append((time.monotonic(), pan, tilt))
                self.has_feedback = True
            elif line == "D":
                self.arrived.set()
            elif line.startswith("R,"):
                try:
                    self.range_cm = float(line[2:])
                    self.range_evt.set()
                except ValueError:
                    pass

    def pose_at(self, t):
        """(pan, tilt) at monotonic time t, interpolated."""
        with self.lock:
            h = list(self.hist)
        if not h:
            if self._scan_t0 is None:
                return 0.0, self.cmd_tilt
            return ((t - self._scan_t0) * self.scan_speed) % 360.0, self.cmd_tilt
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

    # ---------- send ----------
    def _send(self, s):
        if self.ser is None:
            return
        try:
            self.ser.write((s + "\n").encode())
        except serial.SerialException as e:
            print(f"[Serial Error] {e}")

    def scan(self, tilt=0.0):
        self.cmd_tilt = tilt
        self._scan_t0 = time.monotonic()
        self._send(f"S,{tilt:.2f}")

    def goto(self, az, el):
        self.arrived.clear()
        self.cmd_tilt = el
        self._send(f"G,{az:.2f},{el:.2f}")

    def adjust(self, dpan, dtilt):
        self.cmd_tilt += dtilt
        self._send(f"A,{dpan:.2f},{dtilt:.2f}")

    def measure(self, samples=5, timeout=1.0):
        """Median of several ultrasonic readings in metres, or None."""
        vals = []
        for _ in range(samples):
            self.range_evt.clear()
            self._send("U")
            if self.range_evt.wait(timeout / samples) and self.range_cm and self.range_cm > 0:
                vals.append(self.range_cm / 100.0)
        if not vals:
            return None
        vals.sort()
        return vals[len(vals) // 2]

    def fire(self, command):
        self._send(f"F,{command:.2f}")

    def halt(self):
        self._send("H")

    def close(self):
        if self.ser is not None and self.ser.is_open:
            self.halt()
            self.ser.close()
