"""Ping-pong ball launch solver with air drag.

Geometry (all from the launcher's pivot)
  D   : straight-line distance to the cup (ultrasonic, aligned with camera)
  el  : line-of-sight elevation to the cup (deg, from the aimed tilt)
  -> horizontal distance x = D cos(el), height difference y = D sin(el)
  The ball must come down INTO the cup, so we aim at the cup's rim height
  (cup_h above the cup's base if the sensor sees the cup's middle, see
  aim_offset_y) and require it to be descending there.

Physics
  m dv/dt = m g - 1/2 rho Cd A |v| v   (+ optional Magnus lift for spin)
  ITTF ball: m = 2.7 g, d = 40 mm. Cd ~ 0.40-0.50 (fit with real shots).
  The equations are integrated with RK4 and the launch speed found by
  bisection on "height when the ball reaches x".

Wheel/flywheel launchers rarely shoot exactly the speed you command:
calibrate with SpeedCalibration (commanded value -> measured speed).
"""
import math
from dataclasses import dataclass

G = 9.81


@dataclass
class Ball:
    mass: float = 0.0027        # kg
    diameter: float = 0.040     # m
    cd: float = 0.45            # drag coefficient (fit from test shots)
    rho: float = 1.20           # air density kg/m^3
    lift: float = 0.0           # Magnus lift coeff * spin factor (backspin > 0)

    @property
    def k(self):
        """drag acceleration factor: a = -k |v| v"""
        area = math.pi * (self.diameter / 2) ** 2
        return 0.5 * self.rho * self.cd * area / self.mass

    @property
    def kl(self):
        area = math.pi * (self.diameter / 2) ** 2
        return 0.5 * self.rho * self.lift * area / self.mass


def fly(v0, theta_deg, x_target, ball=Ball(), dt=0.001, t_max=3.0):
    """Integrate until horizontal position reaches x_target.
    Returns (y_at_target, vy_at_target, time) or None if it never gets there."""
    th = math.radians(theta_deg)
    x, y = 0.0, 0.0
    vx, vy = v0 * math.cos(th), v0 * math.sin(th)
    k, kl = ball.k, ball.kl

    def acc(vx, vy):
        sp = math.hypot(vx, vy)
        # drag opposes velocity, Magnus lift perpendicular (rotated +90deg)
        ax = -k * sp * vx - kl * sp * vy
        ay = -G - k * sp * vy + kl * sp * vx
        return ax, ay

    t = 0.0
    while t < t_max:
        if vx <= 0:
            return None
        # RK4
        a1 = acc(vx, vy)
        a2 = acc(vx + a1[0] * dt / 2, vy + a1[1] * dt / 2)
        a3 = acc(vx + a2[0] * dt / 2, vy + a2[1] * dt / 2)
        a4 = acc(vx + a3[0] * dt, vy + a3[1] * dt)
        nvx = vx + dt / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
        nvy = vy + dt / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
        nx = x + dt * (vx + nvx) / 2
        ny = y + dt * (vy + nvy) / 2
        if nx >= x_target:
            f = (x_target - x) / (nx - x)
            return y + f * (ny - y), vy + f * (nvy - vy), t + f * dt
        x, y, vx, vy, t = nx, ny, nvx, nvy, t + dt
    return None


def solve_speed(x, y, theta_deg, ball=Ball(), v_lo=0.5, v_hi=30.0, tol=1e-3):
    """Launch speed (m/s) so the ball passes (x, y) DESCENDING at angle theta.
    Returns (v0, entry_angle_deg, flight_time) or None."""
    def miss(v):
        r = fly(v, theta_deg, x, ball)
        return -1e9 if r is None else r[0] - y

    # height at x grows with v up to the point where the ball is still rising
    # at x; we want the slower solution where it is already descending.
    lo, hi = v_lo, None
    v = v_lo
    while v <= v_hi:
        if miss(v) >= 0:
            hi = v
            break
        lo = v
        v *= 1.1
    if hi is None:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if miss(mid) >= 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    v0 = hi
    r = fly(v0, theta_deg, x, ball)
    if r is None:
        return None
    # entry angle from vx at target: recompute quickly
    _, vy, t = r
    # vx at target ~ approximated through a fine re-integration
    vx = _vx_at(v0, theta_deg, x, ball)
    entry = math.degrees(math.atan2(-vy, vx))
    return v0, entry, t


def _vx_at(v0, theta_deg, x_target, ball):
    th = math.radians(theta_deg)
    x, vx, vy, dt, k = 0.0, v0 * math.cos(th), v0 * math.sin(th), 0.001, ball.k
    while x < x_target and vx > 0:
        sp = math.hypot(vx, vy)
        vx += (-k * sp * vx) * dt
        vy += (-G - k * sp * vy) * dt
        x += vx * dt
    return vx


def plan_shot(distance_m, elevation_deg, ball=Ball(), angles=range(30, 71, 5),
              min_entry_deg=35.0, v_max=12.0, aim_offset_y=0.0):
    """Choose launch angle + speed for a cup at (distance, line-of-sight elevation).

    Prefers the launch angle whose solution enters the cup steeply enough
    (>= min_entry_deg, so the ball drops in instead of skimming the rim) and is
    least sensitive to speed error. Returns dict or None."""
    el = math.radians(elevation_deg)
    x = distance_m * math.cos(el)
    y = distance_m * math.sin(el) + aim_offset_y
    best = None
    for th in angles:
        if math.radians(th) <= math.atan2(y, x):
            continue  # must launch above the line of sight
        sol = solve_speed(x, y, th, ball)
        if sol is None:
            continue
        v0, entry, t = sol
        if v0 > v_max or entry < min_entry_deg:
            continue
        # sensitivity: how far the landing point moves for +1% speed
        r = fly(v0 * 1.01, th, x, ball)
        sens = abs(r[0] - y) if r else 1e9
        cand = {"theta_deg": float(th), "v0": v0, "entry_deg": entry,
                "flight_s": t, "x": x, "y": y, "dy_per_1pct": sens}
        if best is None or sens < best["dy_per_1pct"]:
            best = cand
    return best


class SpeedCalibration:
    """Map desired ball speed (m/s) -> launcher command (PWM, rpm, ...).

    Fill it with measured pairs, e.g. from slow-motion video or a two-gate
    timer:  cal = SpeedCalibration([(120, 3.1), (160, 4.6), (200, 6.0)])
    Linear interpolation between points, linear extrapolation at the ends."""

    def __init__(self, pairs):
        self.pts = sorted((v, c) for c, v in pairs)

    def command_for(self, v):
        p = self.pts
        if len(p) < 2:
            raise ValueError("need at least 2 calibration points")
        i = 1
        while i < len(p) - 1 and v > p[i][0]:
            i += 1
        (v0, c0), (v1, c1) = p[i - 1], p[i]
        return c0 + (c1 - c0) * (v - v0) / (v1 - v0)


class TwoWheelLauncher:
    """Ball squeezed between two counter-rotating wheels (DC motors).

    exit speed  v  ~= eff * (rim speed L + rim speed R) / 2
    side spin   w  ~= (rim L - rim R) / ball diameter   -> curves sideways,
                    so both wheels get the SAME rpm.
    eff (0.6-0.95) covers slip and ball compression: fit it from test shots
    (fit_efficiency) - one number, much easier than a full speed table.
    """

    def __init__(self, wheel_diameter_m=0.065, eff=0.80, rpm_max=12000):
        self.d = wheel_diameter_m
        self.eff = eff
        self.rpm_max = rpm_max

    def rpm_for(self, v):
        rim = v / self.eff
        return rim / (math.pi * self.d) * 60.0

    def speed_for(self, rpm):
        return rpm / 60.0 * math.pi * self.d * self.eff

    @staticmethod
    def fit_efficiency(wheel_diameter_m, shots):
        """shots: [(rpm, measured ball speed m/s), ...] -> eff (least squares)."""
        rims = [r / 60.0 * math.pi * wheel_diameter_m for r, _ in shots]
        return sum(r * v for r, (_, v) in zip(rims, shots)) / sum(r * r for r in rims)
