"""Pan axis stepper driven directly from Raspberry Pi GPIO (STEP/DIR driver).

Hardware (see docs/PAN_STEPPER.md):
  57 stepper (1.8 deg, 3.5 A) -> microstep driver (PUL/DIR/ENA, 9-42 V)
  PUL+ GPIO18 (pin 12), DIR+ GPIO24 (pin 18), ENA+ GPIO25 (pin 22, optional),
  PUL-/DIR-/ENA- -> GND (pin 14)

Angles are output (turntable) degrees: right +, 0 = position at power-on.
A separate process makes the step pulses with a trapezoid speed ramp and
counts every step, so angle() is exact as long as no steps are lost.
(A process, not a thread: a Python pulse loop would hold the GIL and slow
the detector down ~10x.)

  st = PanStepper(gear_ratio=4.0)
  st.run(60)          # rotate continuously at 60 deg/s (scan)
  st.goto(90)         # shortest way to 90 deg, arrived.set() when there
  st.move_by(-2.5)    # relative
  st.stop()           # decelerate and hold
  st.angle()          # 0..360

GPIO backend: lgpio (Raspberry Pi OS Bookworm: sudo apt install python3-lgpio).
If lgpio is missing (PC), a fake backend is used so the logic still runs.
"""
import math
import multiprocessing as mp
import queue
import time

FULL_STEPS_PER_REV = 200  # 1.8 deg motor


class _FakeGPIO:
    name = "fake"

    def setup(self, pins):
        pass

    def write(self, pin, level):
        pass

    def close(self):
        pass


class _LGPIO:
    name = "lgpio"

    def __init__(self, chip=0):
        import lgpio
        self.lg = lgpio
        self.h = lgpio.gpiochip_open(chip)

    def setup(self, pins):
        for p in pins:
            self.lg.gpio_claim_output(self.h, p, 0)

    def write(self, pin, level):
        self.lg.gpio_write(self.h, pin, level)

    def close(self):
        self.lg.gpiochip_close(self.h)


def _open_gpio(backend):
    if backend == "fake":
        return _FakeGPIO()
    try:
        return _LGPIO()
    except Exception as e:
        if backend == "lgpio":
            raise
        print(f"[Pan] lgpio unavailable ({e}) -> fake GPIO (motor will not move)")
        return _FakeGPIO()


class _Core:
    """Runs inside the stepper process."""

    def __init__(self, cfg, pos, arrived, cmds):
        self.c, self.pos_shared, self.arrived, self.cmds = cfg, pos, arrived, cmds
        self.gpio = _open_gpio(cfg["backend"])
        self.gpio.setup([p for p in (cfg["pul"], cfg["dir"], cfg["ena"]) if p is not None])
        self.spd, self.max_v, self.accel = cfg["steps_per_deg"], cfg["max_v"], cfg["accel"]
        self.pos, self.v, self.mode, self.run_v, self.target = 0, 0.0, "idle", 0.0, 0
        self.dir_level = None
        self.enable(True)

    def enable(self, on):
        ena = self.c["ena"]
        if ena is not None:
            off_level = 1 if self.c["ena_high_disables"] else 0   # TB6600 type: ENA+ high = free
            self.gpio.write(ena, off_level ^ 1 if on else off_level)

    def set_target(self, t):
        self.target, self.mode = t, "goto"
        if t == self.pos and self.v == 0:
            self.mode = "idle"
            self.arrived.set()
        else:
            self.arrived.clear()

    def handle(self, cmd, arg):
        if cmd == "run":
            self.run_v = max(-self.max_v, min(self.max_v, arg * self.spd))
            self.mode = "run"
            self.arrived.clear()
        elif cmd == "goto":
            d = (arg - self.pos / self.spd + 180.0) % 360.0 - 180.0
            self.set_target(self.pos + round(d * self.spd))
        elif cmd == "move_by":
            base = self.target if self.mode == "goto" else self.pos
            self.set_target(base + round(arg * self.spd))
        elif cmd == "stop":
            if self.v == 0:
                self.mode = "idle"
                self.arrived.set()
            else:
                self.set_target(self.pos + int(math.copysign(int(self.v * self.v / (2 * self.accel)), self.v)))
        elif cmd == "quit":
            return False
        return True

    def desired_v(self):
        if self.mode == "run":
            return self.run_v
        if self.mode == "goto":
            rem = self.target - self.pos
            if rem == 0:
                return 0.0
            return math.copysign(min(self.max_v, max(math.sqrt(2 * self.accel * abs(rem)), 1.0)), rem)
        return 0.0

    def step(self, sign):
        level = int((sign > 0) != self.c["invert"])
        if level != self.dir_level:
            self.gpio.write(self.c["dir"], level)
            self.dir_level = level
            time.sleep(20e-6)                         # DIR setup time
        self.gpio.write(self.c["pul"], 1)
        t = time.perf_counter() + self.c["pulse_s"]
        while time.perf_counter() < t:
            pass
        self.gpio.write(self.c["pul"], 0)
        self.pos += sign
        self.pos_shared.value = self.pos

    def loop(self):
        min_v = math.sqrt(self.accel) * 0.5
        t_prev = time.perf_counter()
        next_step = t_prev
        alive = True
        while alive:
            try:
                while True:
                    alive = self.handle(*self.cmds.get_nowait()) and alive
            except queue.Empty:
                pass
            now = time.perf_counter()
            dt, t_prev = now - t_prev, now
            want = self.desired_v()
            dv = self.accel * dt
            self.v = min(want, self.v + dv) if self.v < want else max(want, self.v - dv)
            if self.mode == "goto" and self.pos == self.target:
                self.v, self.mode = 0.0, "idle"
                self.arrived.set()
            if abs(self.v) < 1e-6:
                next_step = time.perf_counter()
                time.sleep(0.002)
                continue
            if now < next_step:
                gap = next_step - now
                if gap > 0.0004:
                    time.sleep(gap - 0.0003)
                continue
            self.step(1 if self.v > 0 else -1)
            next_step += 1.0 / max(abs(self.v), min_v)
            if next_step < now - 0.05:                # fell far behind: resync
                next_step = now
        self.enable(False)
        self.gpio.close()


def _core_main(cfg, pos, arrived, cmds, ready):
    try:
        core = _Core(cfg, pos, arrived, cmds)
        ready.put(core.gpio.name)
    except Exception as e:
        ready.put(f"error: {e}")
        return
    core.loop()


class PanStepper:
    def __init__(self, pul=18, dir=24, ena=None, microstep=8, gear_ratio=4.0,
                 max_deg_s=120.0, accel_deg_s2=240.0, invert=False,
                 ena_high_disables=True, backend="auto", pulse_us=5):
        self.steps_per_deg = FULL_STEPS_PER_REV * microstep * gear_ratio / 360.0
        cfg = dict(pul=pul, dir=dir, ena=ena, invert=invert, ena_high_disables=ena_high_disables,
                   backend=backend, pulse_s=pulse_us / 1e6, steps_per_deg=self.steps_per_deg,
                   max_v=max_deg_s * self.steps_per_deg, accel=accel_deg_s2 * self.steps_per_deg)
        # Linux (Pi): forked process. Windows/macOS have no fork: run the core in a
        # thread instead (PC tests only - fine with the fake GPIO).
        if "fork" in mp.get_all_start_methods():
            ctx = mp.get_context("fork")
            self._pos = ctx.Value("q", 0, lock=False)   # steps, 0 = power-on position
            self.arrived, self._cmds, ready = ctx.Event(), ctx.Queue(), ctx.Queue()
            self._proc = ctx.Process(target=_core_main, daemon=True,
                                     args=(cfg, self._pos, self.arrived, self._cmds, ready))
        else:
            import threading

            class _V:
                value = 0
            self._pos = _V()
            self.arrived, self._cmds, ready = threading.Event(), queue.Queue(), queue.Queue()
            self._proc = threading.Thread(target=_core_main, daemon=True,
                                          args=(cfg, self._pos, self.arrived, self._cmds, ready))
        self.arrived.set()
        self._proc.start()
        name = ready.get(timeout=10)
        if name.startswith("error"):
            raise RuntimeError(f"[Pan] {name}")
        self.gpio_name = name

    @property
    def pos(self):
        return self._pos.value

    def angle(self):
        """Current output angle, 0..360."""
        return (self._pos.value / self.steps_per_deg) % 360.0

    def angle_unwrapped(self):
        return self._pos.value / self.steps_per_deg

    def _cmd(self, c, arg=None):
        if c != "quit":
            self.arrived.clear() if c != "stop" else None
        self._cmds.put((c, arg))

    def run(self, deg_s):
        """Rotate continuously (negative = left)."""
        self._cmd("run", deg_s)

    def goto(self, deg):
        """Shortest way to absolute output angle deg (0..360 wrap)."""
        self._cmd("goto", deg)

    def move_by(self, ddeg):
        """Relative move from the current target (or position if idle/running)."""
        self._cmd("move_by", ddeg)

    def stop(self):
        """Decelerate to standstill and hold there."""
        self._cmd("stop")

    def wait(self, timeout=None):
        return self.arrived.wait(timeout)

    def close(self):
        if not self._proc.is_alive():
            return
        self.stop()
        self.wait(3)
        self._cmds.put(("quit", None))
        self._proc.join(timeout=2)
        if self._proc.is_alive() and hasattr(self._proc, "terminate"):
            self._proc.terminate()
