"""Serial link to the Arduino that drives the launcher.

Protocol (one ASCII line each, '\\n' terminated)

  Pi -> Arduino
    S                 start scanning: rotate continuously at a constant speed
    G,<az>,<el>       go to absolute pan azimuth / tilt (deg) and hold
    A,<dpan>,<dtilt>  relative correction (deg), for fine aiming
    F                 fire one ball
    H                 halt

  Arduino -> Pi
    P,<pan_deg>       current pan angle, as often as possible (>= 50 Hz)
    D                 arrived at the G target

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
        self.hist = deque(maxlen=512)   # (t, pan)
        self.arrived = threading.Event()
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
                    pan = float(line[2:])
                except ValueError:
                    continue
                with self.lock:
                    self.hist.append((time.monotonic(), pan))
                self.has_feedback = True
            elif line == "D":
                self.arrived.set()

    def pan_at(self, t):
        """Pan angle at monotonic time t (interpolated, unwrapped)."""
        with self.lock:
            h = list(self.hist)
        if not h:
            if self._scan_t0 is None:
                return 0.0
            return ((t - self._scan_t0) * self.scan_speed) % 360.0
        ts = [x[0] for x in h]
        i = bisect.bisect_left(ts, t)
        if i <= 0:
            return h[0][1]
        if i >= len(h):
            return h[-1][1]
        (t0, p0), (t1, p1) = h[i - 1], h[i]
        dp = (p1 - p0 + 180.0) % 360.0 - 180.0
        return (p0 + dp * (t - t0) / max(t1 - t0, 1e-6)) % 360.0

    # ---------- send ----------
    def _send(self, s):
        if self.ser is None:
            return
        try:
            self.ser.write((s + "\n").encode())
        except serial.SerialException as e:
            print(f"[Serial Error] {e}")

    def scan(self):
        self._scan_t0 = time.monotonic()
        self._send("S")

    def goto(self, az, el):
        self.arrived.clear()
        self._send(f"G,{az:.2f},{el:.2f}")

    def adjust(self, dpan, dtilt):
        self._send(f"A,{dpan:.2f},{dtilt:.2f}")

    def fire(self):
        self._send("F")

    def halt(self):
        self._send("H")

    def close(self):
        if self.ser is not None and self.ser.is_open:
            self.halt()
            self.ser.close()
