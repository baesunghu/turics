"""Byte transport under the protocol: how lines actually reach the Arduino.

LauncherLink only calls write_line / read_line / close, so swapping USB serial
for something else (Bluetooth, I2C, a simulator) means writing one class here.

  DummyTransport   no Arduino yet: sends go nowhere (optionally printed),
                   nothing is ever received. The link then estimates pan
                   from time, so the scan logic still runs.
  SimTransport     fake Arduino in software: moves a virtual pan/tilt at
                   limited speed and answers P / D / R like the real one.
  SerialTransport  real USB/UART serial (pyserial).
  PiPanTransport   pan stepper on Pi GPIO + another transport (Arduino) for
                   tilt / ultrasonic / fire. Looks like one Arduino to the link.
"""
import math
import queue
import threading
import time


class Transport:
    connected = False

    def write_line(self, line):
        """Send one line (without '\\n')."""
        raise NotImplementedError

    def read_line(self):
        """Return one received line (str), or None if nothing arrived (may block briefly)."""
        raise NotImplementedError

    def close(self):
        pass


class DummyTransport(Transport):
    """Placeholder while no Arduino is attached."""

    def __init__(self, echo=False):
        self.echo = echo  # True: print every line that would be sent

    def write_line(self, line):
        if self.echo:
            print(f"[Link->] {line}")
        # TODO(Arduino): nothing to send to yet
        pass

    def read_line(self):
        # TODO(Arduino): nothing to receive yet
        time.sleep(0.05)
        return None


class SimTransport(Transport):
    """Fake Arduino. Behaves like docs/ARDUINO.md describes, without hardware.

    Pan/tilt move at limited speed, "P" is sent at `rate_hz`, "D" when a G
    target is reached, "R" answers "U" with `distance_cm` (+ noise).
    The camera does not really turn, so the image will not follow the pose.
    """
    connected = True

    def __init__(self, scan_deg_per_s=60.0, pan_deg_per_s=120.0, tilt_deg_per_s=60.0,
                 tilt_min=-30.0, tilt_max=60.0, distance_cm=300.0, rate_hz=50, echo=False):
        self.scan_speed, self.pan_speed, self.tilt_speed = scan_deg_per_s, pan_deg_per_s, tilt_deg_per_s
        self.tilt_min, self.tilt_max = tilt_min, tilt_max
        self.distance_cm, self.rate_hz, self.echo = distance_cm, rate_hz, echo
        self.pan = self.tilt = 0.0
        self.goal = None            # (pan, tilt) while moving to a G target
        self.tilt_goal = 0.0
        self.scanning = False
        self._silent_goal = False   # A moves reply no D
        self.rpm = 0.0
        self.shots = 0
        self.out = queue.Queue()
        self.lock = threading.Lock()
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    # Pi -> fake Arduino
    def write_line(self, line):
        if self.echo:
            print(f"[Sim<-] {line}")
        cmd, _, rest = line.partition(",")
        try:
            v = [float(x) for x in rest.split(",")] if rest else []
        except ValueError:
            return
        with self.lock:
            if cmd == "S" and v:
                self.scanning, self.goal = True, None
                self.tilt_goal = self._clamp(v[0])
            elif cmd == "G" and len(v) >= 2:
                self.scanning = False
                self.goal = (v[0] % 360.0, self._clamp(v[1]))
                self._silent_goal = False
            elif cmd == "A" and len(v) >= 2:
                self.scanning = False
                gp, gt = self.goal if self.goal else (self.pan, self.tilt)
                self.goal = ((gp + v[0]) % 360.0, self._clamp(gt + v[1]))
                self._silent_goal = True
            elif cmd == "U":
                d = self.distance_cm + (time.monotonic() * 7919 % 1 - 0.5) * 2.0  # +-1 cm
                self.out.put(f"R,{d:.1f}")
            elif cmd == "F" and v:
                self.rpm = v[0]
                self.shots += 1
                print(f"[Sim] FIRE #{self.shots}: {self.rpm:.0f} rpm at pan {self.pan:.1f} tilt {self.tilt:.1f}")
            elif cmd == "H":
                self.scanning, self.goal, self.rpm = False, None, 0.0
            # T / N (fixed mode) need no reply

    def _clamp(self, t):
        return min(max(t, self.tilt_min), self.tilt_max)

    @staticmethod
    def _step(cur, goal, max_step, wrap):
        d = ((goal - cur + 180.0) % 360.0 - 180.0) if wrap else goal - cur
        if abs(d) <= max_step:
            return goal, True
        return cur + math.copysign(max_step, d), False

    def _loop(self):
        dt = 1.0 / self.rate_hz
        while self._running:
            time.sleep(dt)
            with self.lock:
                if self.scanning:
                    self.pan = (self.pan + self.scan_speed * dt) % 360.0
                    self.tilt, _ = self._step(self.tilt, self.tilt_goal, self.tilt_speed * dt, False)
                elif self.goal is not None:
                    self.pan, ok_p = self._step(self.pan, self.goal[0], self.pan_speed * dt, True)
                    self.pan %= 360.0
                    self.tilt, ok_t = self._step(self.tilt, self.goal[1], self.tilt_speed * dt, False)
                    if ok_p and ok_t:
                        if not self._silent_goal:
                            self.out.put("D")
                        self.goal, self._silent_goal = None, False
                self.out.put(f"P,{self.pan:.2f},{self.tilt:.2f}")

    # fake Arduino -> Pi
    def read_line(self):
        try:
            return self.out.get(timeout=0.05)
        except queue.Empty:
            return None

    def close(self):
        self._running = False


class SerialTransport(Transport):
    def __init__(self, port, baud=115200):
        import serial  # only needed when a real Arduino is used
        self._serial = serial
        self.ser = serial.Serial(port, baud, timeout=0.05, write_timeout=0.1)
        time.sleep(2)  # Arduino resets when the port opens
        self.connected = True

    def write_line(self, line):
        try:
            self.ser.write((line + "\n").encode())
        except self._serial.SerialException as e:
            print(f"[Serial Error] {e}")

    def read_line(self):
        try:
            line = self.ser.readline().decode(errors="ignore").strip()
        except self._serial.SerialException:
            time.sleep(0.1)
            return None
        return line or None

    def close(self):
        if self.ser.is_open:
            self.ser.close()


class PiPanTransport(Transport):
    """Pan on the Pi (turics.pan_stepper.PanStepper), everything else forwarded.

    The inner transport (serial Arduino, "sim" or "dummy") still receives every
    command; the Arduino uses only the tilt part (see docs/ARDUINO.md).
    This class answers like one Arduino would:
      P,<pan from the Pi stepper>,<tilt from the Arduino's P>   at rate_hz
      D  when the pan arrived AND the Arduino said D (or has no feedback)
      R  passed through from the Arduino
    """

    def __init__(self, pan, inner, scan_deg_per_s=60.0, rate_hz=50):
        self.pan, self.inner = pan, inner
        self.scan_speed, self.rate_hz = scan_deg_per_s, rate_hz
        self.connected = True
        self.tilt = self.tilt_cmd = 0.0
        self.tilt_feedback = False   # Arduino sent P at least once
        self.wait_d = False          # a G is in progress
        self.tilt_done = True
        self.out = queue.Queue()
        self.lock = threading.Lock()
        self._running = True
        threading.Thread(target=self._inner_reader, daemon=True).start()
        threading.Thread(target=self._pose_loop, daemon=True).start()

    def write_line(self, line):
        cmd, _, rest = line.partition(",")
        try:
            v = [float(x) for x in rest.split(",")] if rest else []
        except ValueError:
            v = []
        if cmd == "S" and v:
            self.pan.run(self.scan_speed)
            with self.lock:
                self.tilt_cmd = v[0]
                self.wait_d = False
        elif cmd == "G" and len(v) >= 2:
            self.pan.goto(v[0])
            with self.lock:
                self.tilt_cmd = v[1]
                self.wait_d, self.tilt_done = True, False
        elif cmd == "A" and len(v) >= 2:
            self.pan.move_by(v[0])
            with self.lock:
                self.tilt_cmd = self.tilt_cmd + v[1]
        elif cmd == "H":
            self.pan.stop()
            with self.lock:
                self.wait_d = False
        self.inner.write_line(line)

    def _inner_reader(self):
        while self._running:
            line = self.inner.read_line()
            if not line:
                continue
            kind, _, rest = line.partition(",")
            if kind == "P":
                parts = rest.split(",")
                try:
                    t = float(parts[1]) if len(parts) > 1 else None
                except ValueError:
                    t = None
                if t is not None:
                    with self.lock:
                        self.tilt, self.tilt_feedback = t, True
            elif kind == "D":
                with self.lock:
                    self.tilt_done = True
            else:
                self.out.put(line)        # R and anything else: pass through

    def _pose_loop(self):
        dt = 1.0 / self.rate_hz
        while self._running:
            time.sleep(dt)
            with self.lock:
                tilt = self.tilt if self.tilt_feedback else self.tilt_cmd
                if self.wait_d and self.pan.arrived.is_set() \
                        and (self.tilt_done or not self.tilt_feedback):
                    self.wait_d = False
                    self.out.put("D")
            self.out.put(f"P,{self.pan.angle():.2f},{tilt:.2f}")

    def read_line(self):
        try:
            return self.out.get(timeout=0.05)
        except queue.Empty:
            return None

    def close(self):
        self._running = False
        self.pan.close()
        self.inner.close()


def open_transport(port, baud=115200, echo=False, pan=None, **sim_kw):
    """port: "dummy" / None -> DummyTransport, "sim" -> SimTransport (fake Arduino),
    otherwise a serial device; falls back to dummy if it cannot be opened.
    pan: a PanStepper -> pan runs on the Pi, the above carries tilt etc."""
    if pan is not None:
        inner = open_transport(port, baud, echo, **sim_kw)
        print("[Link] pan stepper on Pi GPIO + tilt via the transport above")
        return PiPanTransport(pan, inner, scan_deg_per_s=sim_kw.get("scan_deg_per_s", 60.0))
    if port == "sim":
        print("[Link] simulated Arduino")
        return SimTransport(echo=echo, **sim_kw)
    if port in (None, "", "dummy"):
        print("[Link] dummy transport (no Arduino)")
        return DummyTransport(echo)
    try:
        t = SerialTransport(port, baud)
        print(f"[Link] serial {port} @ {baud}")
        return t
    except Exception as e:
        print(f"[Link] serial unavailable ({e}) -> dummy transport")
        return DummyTransport(echo)
