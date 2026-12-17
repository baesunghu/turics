"""Pan stepper bench test on the Pi (no camera / Arduino needed).

Wiring and DIP switches: docs/PAN_STEPPER.md. Ctrl+C stops the motor.

  python3 tools/pan_test.py motor 1        # motor shaft: exactly 1 turn right, then back
  python3 tools/pan_test.py motor -1       # 1 turn left
  python3 tools/pan_test.py deg 90 --gear 4     # turntable +90 deg and back
  python3 tools/pan_test.py spin 60 --seconds 6 --gear 4   # scan-like rotation

Finding the gear ratio: mark one tooth of the big gear, run
  python3 tools/pan_test.py motor 10
and see how far the big gear turned: ratio = 10 / (big gear turns).
Or count the teeth: ratio = big gear teeth / motor gear teeth.
"""
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from turics.pan_stepper import PanStepper  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["motor", "deg", "spin"])
    ap.add_argument("value", type=float, help="motor turns / turntable deg / deg per s")
    ap.add_argument("--gear", type=float, default=4.0, help="gear ratio (turntable)")
    ap.add_argument("--microstep", type=int, default=8)
    ap.add_argument("--speed", type=float, default=60.0, help="max turntable deg/s for moves")
    ap.add_argument("--accel", type=float, default=120.0, help="turntable deg/s^2")
    ap.add_argument("--seconds", type=float, default=6.0, help="spin duration")
    ap.add_argument("--pul", type=int, default=18)
    ap.add_argument("--dir", type=int, default=24)
    ap.add_argument("--ena", type=int, default=None)
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--no-return", action="store_true", help="do not go back to 0")
    a = ap.parse_args()

    gear = 1.0 if a.what == "motor" else a.gear
    st = PanStepper(pul=a.pul, dir=a.dir, ena=a.ena, microstep=a.microstep, gear_ratio=gear,
                    max_deg_s=a.speed * (a.gear if a.what == "motor" else 1.0),
                    accel_deg_s2=a.accel * (a.gear if a.what == "motor" else 1.0),
                    invert=a.invert)
    print(f"GPIO backend: {st.gpio_name} | {st.steps_per_deg * 360:.0f} steps per "
          f"{'motor' if a.what == 'motor' else 'turntable'} turn")
    try:
        if a.what in ("motor", "deg"):
            deg = a.value * 360.0 if a.what == "motor" else a.value
            t0 = time.perf_counter()
            st.move_by(deg)
            while not st.wait(0.5):
                print(f"  at {st.angle_unwrapped():8.1f} deg")
            print(f"moved {st.angle_unwrapped():.1f} deg in {time.perf_counter() - t0:.2f} s "
                  f"({st.pos} steps)")
            if not a.no_return:
                time.sleep(1)
                st.move_by(-deg)
                st.wait()
                print(f"back at {st.angle_unwrapped():.1f} deg")
        else:
            st.run(a.value)
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < a.seconds:
                time.sleep(1)
                print(f"  {st.angle():6.1f} deg")
            st.stop()
            st.wait()
            if not a.no_return:
                st.goto(0)
                st.wait()
            print(f"done, at {st.angle():.1f} deg")
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        st.close()


if __name__ == "__main__":
    main()
