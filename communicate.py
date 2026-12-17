"""360-degree ping-pong launcher: scan one turn, pick the odd-coloured cup,
turn to it, fine-aim on the live image, fire.  Serial protocol: turics/link.py.

Model: single-class cup detector fine-tuned with tools/finetune_cup.py and
exported with tools/export_ncnn_fast.py (raw head, 256x192 input).
"""
import math
import statistics
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, render_template_string
from picamera2 import Picamera2

from turics.color_select import OddCupSelector, cup_color
from turics.ballistics import Ball, SpeedCalibration, TwoWheelLauncher, plan_shot
from turics.detector import FastDetector
from turics.link import LauncherLink
from turics.transport import open_transport
from turics.scan import Scanner, fine_aim

# ============================================================
# 1. Configuration
#    [입력] 표시 = 실제 장비에 맞게 직접 넣어야 하는 값 (grep "\[입력\]")
#    [조정] 표시 = 테스트해 보고 필요하면 바꾸는 값
# ============================================================

IMG_W, IMG_H = 320, 240          # camera
# IMX219 640x480 mode = 2x2 binned centre crop (1280x960 of 3280x2464) -> ~26.5 x 20 deg.
# Narrow view so a cup at 3 m is ~13x17 px in the model input (full-FOV 1640x1232 would be ~6x7 px).
SENSOR_SIZE = (640, 480)         # [조정] 넓게 보려면 (1640, 1232) + HFOV 62.2 / VFOV 48.8 + CAMERA_FPS 40
CAMERA_FPS = 60
IN_W, IN_H = 256, 192            # [조정] 모델 입력. 20ms 넘으면 224, 160 (32의 배수)

MODEL_DIR = "yolo11n_cup_ncnn_model"
USE_INT8 = False                 # [조정] tools/quantize_int8.sh 실행 후 True
NCNN_THREADS = 3                 # Pi bench: 4 threads ~290ms vs 3 threads ~50ms (256x192)

CONF = 0.40                      # [조정] 컵 탐지 기준. 오탐 많으면 올림, 놓치면 내림
IOU_THRESHOLD = 0.45
MAX_DET = 10

SERIAL_PORT = "/dev/ttyACM0"     # [입력] Arduino 포트 (ls /dev/ttyACM* /dev/ttyUSB*)
SERIAL_BAUD = 115200             # [입력] Arduino Serial.begin() 값과 같게
# Arduino 없이: "dummy" = 아무것도 안 보냄 / "sim" = 가짜 Arduino (각도·도착·거리 응답 흉내)
# 포트를 못 열면 자동으로 dummy. 프로토콜: docs/ARDUINO.md
SIM_DISTANCE_CM = 300.0          # [조정] "sim"일 때 초음파가 돌려줄 거리(cm)

# Pan stepper driven by the Pi itself (tilt / ultrasonic / fire stay on the Arduino).
# Wiring and DIP switches: docs/PAN_STEPPER.md. Angle 0 = position at power-on.
PAN_ON_PI = True                 # [입력] False: 팬도 Arduino가 돌림
PAN_PUL_GPIO = 18                # [입력] 드라이버 PUL+ (12번 핀)
PAN_DIR_GPIO = 24                # [입력] 드라이버 DIR+ (18번 핀)
PAN_ENA_GPIO = None              # [입력] 드라이버 ENA+ 를 연결했으면 25 (22번 핀)
PAN_MICROSTEP = 8                # [입력] 드라이버 DIP 마이크로스텝 (8 = 1600 pulse/rev)
PAN_GEAR_RATIO = 4.0             # [입력] 큰 기어 톱니수 / 모터 기어 톱니수 (tools/pan_test.py 로 확인)
PAN_MAX_DEG_S = 120.0            # [조정] 이동 최고 속도 (턴테이블 기준 deg/s)
PAN_ACCEL_DEG_S2 = 240.0         # [조정] 가속도. 모터가 탈조(드르륵)하면 낮춤
PAN_INVERT = False               # [조정] 오른쪽(+) 명령에 왼쪽으로 돌면 True
LINK_ECHO = False                # [조정] True: Arduino로 보낼 명령을 터미널에 출력 (프로토콜 확인용)
JPEG_QUALITY = 80
REPORT_INTERVAL = 1.0

HFOV_DEG = 26.5                  # [입력] 가로 시야각. 640x480 crop 기준 (센서 전체면 62.2)
VFOV_DEG = 20.0                  # [입력] 세로 시야각. 640x480 crop 기준 (센서 전체면 48.8)
CENTER_X, CENTER_Y = IMG_W / 2, IMG_H / 2
FX = CENTER_X / math.tan(math.radians(HFOV_DEG / 2))
FY = CENTER_Y / math.tan(math.radians(VFOV_DEG / 2))

# "fixed": camera does not move. Every frame: pick the odd-coloured cup among
#          the cups in view and send "T,<angle_x>,<angle_y>" (or "N" if none).
# "scan" : 360-degree launcher with pan/tilt motors (scan -> aim -> fire).
MODE = "fixed"                   # [입력] 회전/틸트 장치 있으면 "scan"
# [조정] 카메라 읽는 방식
#   "sequential": 새 사진이 찍히면 바로 추론 -> 지연이 가장 짧음 (FPS는 낮을 수 있음)
#   "threaded"  : 별도 스레드가 계속 받아 두고 최신 사진 사용 -> FPS는 높지만 지연 +8~11ms (PC 시뮬레이션)
CAPTURE_MODE = "sequential"

# Launcher / scan
SCAN_DEG_PER_S = 60.0        # [조정] 스캔 회전 속도(deg/s). PAN_ON_PI면 Pi가 이 속도로 돌림
SCAN_TURN_DEG = 365.0        # a little over one turn so the seam is covered
# Tilt rows scanned one after another. VFOV is ~20 deg, so rows 16 deg apart
# overlap a little: [-8, 8] covers about -18..+18 deg (cups near camera height).
SCAN_TILTS = [-8.0, 8.0]   # [입력] 스캔할 틸트 단. 컵이 한 화면 높이 안이면 [0.0]
ROW_SETTLE_S = 0.6           # time to move tilt between rows
AIM_TOL_DEG = 0.7            # [조정] fire when |error| below this on both axes
AIM_GAIN = 0.8               # fraction of the measured error sent per step
AIM_SETTLE_S = 0.15          # wait after each correction (motion blur)
AIM_TIMEOUT_S = 4.0
GOTO_TIMEOUT_S = 6.0
EXPOSURE_US = 4000           # [조정] 노출(us). 화면이 어두우면 늘림 (대신 회전 중 번짐)
CAPTURE_LAG_S = 0.010        # capture_array() return -> mid-exposure

# Shot (ballistics with air drag, turics/ballistics.py)
CUP_DIAMETER_M = 0.09        # [입력] 컵 입구 지름(m). ultrasonic hits the cup's near wall -> add radius
CUP_HEIGHT_M = 0.12          # [입력] 컵 높이(m). camera aims at the cup's middle; rim is +h/2
BALL_CD = 0.45               # [조정] 공기저항 계수. 계속 짧으면 내리고 길면 올림
LAUNCH_ANGLES = range(25, 71, 5)  # [입력] 틸트가 실제로 갈 수 있는 발사각 범위(deg)
MIN_ENTRY_DEG = 35.0         # ball must drop into the cup this steeply
# Two DC-motor wheels; both run at the same rpm (different rpm = side spin)
WHEEL_DIAMETER_M = 0.065     # [입력] 발사 바퀴 지름(m)
WHEEL_EFF = 0.80             # [입력] 효율. 시험 발사 후 TwoWheelLauncher.fit_efficiency()로 구함
WHEEL_RPM_MAX = 12000        # [입력] 모터 최대 RPM
V_MAX = 10.0                 # cap on ball speed (m/s)
# Optional measured (rpm, ball speed m/s) table; overrides WHEEL_EFF if >= 2
SPEED_CAL = []               # [조정] 예: [(1000, 2.7), (1700, 4.6), (2300, 6.3)]

DEG_PER_PX = HFOV_DEG / IMG_W

# ============================================================
# 2. Model / serial
# ============================================================

# pan stepper process is forked first, before NCNN starts its threads
pan_motor = None
if PAN_ON_PI:
    from turics.pan_stepper import PanStepper
    pan_motor = PanStepper(pul=PAN_PUL_GPIO, dir=PAN_DIR_GPIO, ena=PAN_ENA_GPIO,
                           microstep=PAN_MICROSTEP, gear_ratio=PAN_GEAR_RATIO,
                           max_deg_s=PAN_MAX_DEG_S, accel_deg_s2=PAN_ACCEL_DEG_S2,
                           invert=PAN_INVERT)
detector = FastDetector(MODEL_DIR, IN_W, IN_H, conf=CONF, iou=IOU_THRESHOLD,
                        threads=NCNN_THREADS, max_det=MAX_DET, int8=USE_INT8)
print(f"[NCNN] {MODEL_DIR} {IN_W}x{IN_H} int8={USE_INT8} threads={NCNN_THREADS}")
link = LauncherLink(open_transport(SERIAL_PORT, SERIAL_BAUD, echo=LINK_ECHO, pan=pan_motor,
                                   scan_deg_per_s=SCAN_DEG_PER_S, distance_cm=SIM_DISTANCE_CM),
                    SCAN_DEG_PER_S)

app = Flask(__name__)
frame_lock = threading.Lock()
latest_vis = None          # raw frame + overlays; JPEG encoded in the HTTP thread
status = {"state": "INIT", "info": ""}
viewer_lock = threading.Lock()
viewer_count = 0           # web viewers; 0 -> skip drawing overlays


class FrameGrabber:
    """Capture thread (from nemong0428/turics fix): keeps only the newest frame,
    so the tracking loop never waits on the camera while inference runs."""

    def __init__(self, cam, threaded=True):
        self.cam = cam
        self.threaded = threaded
        self.cond = threading.Condition()
        self.frame, self.t_cap, self.id = None, 0.0, 0
        self.error = None
        if threaded:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.error is None:
            try:
                f = self.cam.capture_array()
            except Exception as e:
                self.error = e
                with self.cond:
                    self.cond.notify_all()
                break
            t = time.monotonic() - CAPTURE_LAG_S
            with self.cond:
                self.frame, self.t_cap, self.id = f, t, self.id + 1
                self.cond.notify_all()

    def get(self, last_id):
        """Block until a frame newer than last_id arrives -> (frame, t_cap, id)."""
        if not self.threaded:   # sequential: wait for the next exposure, use it at once
            f = self.cam.capture_array()
            self.id += 1
            return f, time.monotonic() - CAPTURE_LAG_S, self.id
        with self.cond:
            while self.id == last_id and self.error is None:
                self.cond.wait(1.0)
            if self.error is not None:
                raise RuntimeError(f"camera capture failed: {self.error}")
            return self.frame, self.t_cap, self.id

HTML_PAGE = """<!DOCTYPE html><html lang="ko"><head><meta charset="UTF-8">
<title>Turics Launcher</title><style>body{background:#111;color:#eee;
font-family:sans-serif;text-align:center}img{width:640px;max-width:95%}</style>
</head><body><h2>Turics Launcher</h2><img src="/video_feed">
<p><a href="/scan" style="color:#8cf">다시 스캔</a></p></body></html>"""


def calculate_angles(cx, cy):
    return (math.degrees(math.atan((cx - CENTER_X) / FX)),
            math.degrees(math.atan((CENTER_Y - cy) / FY)))


def add_colors(frame, dets):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for d in dets:
        d["color"] = cup_color(hsv, d["xyxy"])


def draw(frame, dets, pan, tilt):
    vis = frame.copy()
    cv2.drawMarker(vis, (int(CENTER_X), int(CENTER_Y)), (255, 255, 255),
                   cv2.MARKER_CROSS, 20, 1)
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        hue = d["color"][0]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 1)
        cv2.putText(vis, f"{d['conf']:.2f} h:{'-' if hue is None else int(hue)}",
                    (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
    cv2.putText(vis, f"{status['state']} pan:{pan:.1f} tilt:{tilt:.1f} {status['info']}", (6, IMG_H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
    return vis

# ============================================================
# 3. Scan -> pick -> goto -> fine aim -> fire
# ============================================================

rescan = threading.Event()
ball = Ball(cd=BALL_CD)
speed_cal = SpeedCalibration(SPEED_CAL) if len(SPEED_CAL) >= 2 else None
wheels = TwoWheelLauncher(WHEEL_DIAMETER_M, WHEEL_EFF, WHEEL_RPM_MAX)


def plan_and_tilt(az, el):
    """Camera is centred on the cup: measure distance, solve the shot, tilt to
    the launch angle. Returns {'command', 'info'} or None."""
    d = link.measure()
    if d is None:
        print("[Shot] no ultrasonic reading")
        return None
    d += CUP_DIAMETER_M / 2
    shot = plan_shot(d, el, ball, LAUNCH_ANGLES, MIN_ENTRY_DEG, V_MAX,
                     aim_offset_y=CUP_HEIGHT_M / 2)
    if shot is None:
        print(f"[Shot] no solution for D={d:.2f} m el={el:+.1f}")
        return None
    cmd = speed_cal.command_for(shot["v0"]) if speed_cal else wheels.rpm_for(shot["v0"])
    if cmd > WHEEL_RPM_MAX:
        print(f"[Shot] needs {cmd:.0f} rpm > max {WHEEL_RPM_MAX}")
        return None
    info = (f"D {d:.2f}m el {el:+.1f} -> launch {shot['theta_deg']:.0f}deg "
            f"{shot['v0']:.2f}m/s ({cmd:.0f} rpm) entry {shot['entry_deg']:.0f}deg")
    print("[Shot]", info)
    link.goto(az, shot["theta_deg"])
    return {"command": cmd, "info": info}


def tracker_worker():
    global latest_vis
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(
        main={"size": (IMG_W, IMG_H), "format": "RGB888"},  # BGR byte order
        # sensor mode decides the field of view (see SENSOR_SIZE)
        sensor={"output_size": SENSOR_SIZE, "bit_depth": 10},
        buffer_count=2, queue=False,
        controls={"FrameRate": CAMERA_FPS, "ExposureTime": EXPOSURE_US}))
    cam.start()
    time.sleep(1)
    for _ in range(3):
        detector(cam.capture_array())  # warm-up
    if CAPTURE_MODE not in ("sequential", "threaded"):
        raise ValueError(f"CAPTURE_MODE must be 'sequential' or 'threaded', not {CAPTURE_MODE!r}")
    grab = FrameGrabber(cam, threaded=CAPTURE_MODE == "threaded")
    print(f"[Camera] capture mode: {CAPTURE_MODE}")

    if MODE == "fixed":
        return fixed_worker(cam, grab)

    scanner = Scanner()
    target = None
    row = 0
    state, t_state = "SCAN", time.monotonic()
    link.scan(SCAN_TILTS[0])
    t_last_adj = 0.0
    shot_cmd = 0.0
    times = []
    t_report = time.monotonic()

    def set_state(s, info=""):
        nonlocal state, t_state
        state, t_state = s, time.monotonic()
        status.update(state=s, info=info)
        print(f"[State] {s} {info}")

    set_state("SCAN")
    fid = 0
    try:
        while True:
            frame, t_cap, fid = grab.get(fid)
            t0 = time.perf_counter()
            dets = detector(frame)
            add_colors(frame, dets)
            times.append((time.perf_counter() - t0) * 1000)
            pan, tilt = link.pose_at(t_cap)
            now = time.monotonic()

            if rescan.is_set():
                rescan.clear()
                scanner.reset()
                row = 0
                link.scan(SCAN_TILTS[0])
                set_state("SCAN", f"row 1/{len(SCAN_TILTS)}")

            elif state == "SCAN":
                if now - t_state < ROW_SETTLE_S:   # tilt still moving to the row
                    pass
                else:
                    travel = scanner.update(pan, dets, calculate_angles, DEG_PER_PX, tilt)
                    status["info"] = (f"row {row + 1}/{len(SCAN_TILTS)} {travel:.0f}/"
                                      f"{SCAN_TURN_DEG:.0f}deg cups:{len(scanner.cups())}")
                if now - t_state >= ROW_SETTLE_S and scanner.travel >= SCAN_TURN_DEG \
                        and row + 1 < len(SCAN_TILTS):
                    row += 1
                    scanner.new_row()
                    link.scan(SCAN_TILTS[row])
                    set_state("SCAN", f"row {row + 1}/{len(SCAN_TILTS)}")
                elif now - t_state >= ROW_SETTLE_S and scanner.travel >= SCAN_TURN_DEG:
                    link.halt()
                    target, why = scanner.pick()
                    for c in scanner.cups():
                        print(f"  cup az {c.az:6.1f} el {c.el:+5.1f} hits {c.hits:3d} "
                              f"feat {np.round(c.feature, 2)}{'  <- TARGET' if c is target else ''}")
                    if target is None:
                        set_state("IDLE", why)
                    else:
                        link.goto(target.az, target.el)
                        set_state("GOTO", f"az {target.az:.1f} ({why})")

            elif state == "GOTO":
                if link.arrived.is_set() or (not link.has_feedback and now - t_state > 1.5) \
                        or now - t_state > GOTO_TIMEOUT_S:
                    set_state("AIM")
                    t_last_adj = now

            elif state == "SHOOT":
                # wait until the launcher reached the launch angle, then fire
                if link.arrived.is_set() or now - t_state > GOTO_TIMEOUT_S \
                        or (not link.has_feedback and now - t_state > 1.0):
                    link.fire(shot_cmd)
                    set_state("FIRED", status["info"])

            elif state == "AIM":
                if now - t_last_adj >= AIM_SETTLE_S:
                    err = fine_aim(dets, target.feature, calculate_angles)
                    if err is None:
                        status["info"] = "target not in view"
                    else:
                        ex, ey = err
                        status["info"] = f"err {ex:+.2f},{ey:+.2f}"
                        if abs(ex) < AIM_TOL_DEG and abs(ey) < AIM_TOL_DEG:
                            shot = plan_and_tilt(pan + ex, tilt + ey)
                            if shot is None:
                                set_state("IDLE", "no valid shot")
                            else:
                                set_state("SHOOT", shot["info"])
                                shot_cmd = shot["command"]
                        else:
                            link.move_by(ex * AIM_GAIN, ey * AIM_GAIN)
                            t_last_adj = now
                if state == "AIM" and now - t_state > AIM_TIMEOUT_S:
                    set_state("IDLE", "aim timeout")

            if viewer_count:
                vis = draw(frame, dets, pan, tilt)
                with frame_lock:
                    latest_vis = vis

            if now - t_report >= REPORT_INTERVAL and times:
                print(f"[{len(times) / (now - t_report):.1f} FPS] INFER+POST "
                      f"{statistics.fmean(times):.1f}ms (p95 {np.percentile(times, 95):.1f}) "
                      f"| {state} pan {pan:.1f} tilt {tilt:.1f} | cups {len(dets)}")
                times, t_report = [], now
    except Exception as e:
        print(f"[Tracker Error] {type(e).__name__}: {e}")
    finally:
        cam.stop()
        cam.close()
        link.close()

def fixed_worker(cam, grab):
    """Camera does not move: odd cup among the cups in view, every frame."""
    global latest_vis
    selector = OddCupSelector()
    status.update(state="FIXED", info="")
    times, t_report = [], time.monotonic()
    fid = 0
    try:
        while True:
            frame, _, fid = grab.get(fid)
            t0 = time.perf_counter()
            dets = detector(frame)
            target, _ = selector.select(frame, dets)   # also fills d["color"]
            times.append((time.perf_counter() - t0) * 1000)
            if target is None:
                link.no_target()
                status["info"] = f"cups {len(dets)}: no target"
            else:
                ax, ay = calculate_angles(*target["center"])
                link.target(ax, ay)
                status["info"] = f"cups {len(dets)} target X:{ax:+.1f} Y:{ay:+.1f}"
            if viewer_count:
                vis = draw(frame, dets, 0.0, 0.0)
                if target is not None:
                    x1, y1, x2, y2 = target["xyxy"]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                with frame_lock:
                    latest_vis = vis
            now = time.monotonic()
            if now - t_report >= REPORT_INTERVAL and times:
                print(f"[{len(times) / (now - t_report):.1f} FPS] INFER+POST "
                      f"{statistics.fmean(times):.1f}ms (p95 {np.percentile(times, 95):.1f}) "
                      f"| {status['info']}")
                times, t_report = [], now
    except Exception as e:
        print(f"[Tracker Error] {type(e).__name__}: {e}")
    finally:
        cam.stop()
        cam.close()
        link.close()


# ============================================================
# 4. Flask (JPEG encoding happens here, off the tracking loop)
# ============================================================


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/scan")
def scan_again():
    rescan.set()
    return "rescan requested <a href='/'>back</a>"


@app.route("/video_feed")
def video_feed():
    def gen():
        global viewer_count
        with viewer_lock:
            viewer_count += 1
        last = None
        try:
            while True:
                with frame_lock:
                    vis = latest_vis
                if vis is None or vis is last:
                    time.sleep(0.02)
                    continue
                last = vis
                ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        finally:
            with viewer_lock:
                viewer_count -= 1
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    threading.Thread(target=tracker_worker, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
