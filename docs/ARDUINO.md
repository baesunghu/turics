# Arduino 구현 명세 (Pi ↔ Arduino 프로토콜)

Pi(`communicate.py`)가 보내는 명령을 Arduino가 어떻게 처리해야 하는지 정리한 문서입니다.
Pi 쪽 코드: 메시지 형식 `turics/protocol.py`, 함수 `turics/link.py`, 통신 `turics/transport.py`.
Arduino 없이 시험할 때는 `communicate.py`에서 `SERIAL_PORT = "sim"`(가짜 Arduino)으로 두면 됩니다.

> **현재 설계: 팬은 Pi가 직접 돌립니다** (`PAN_ON_PI = True`, `docs/PAN_STEPPER.md`).
> 이 경우 Arduino는 **틸트·초음파·발사만** 담당합니다. 명령은 아래 표 그대로 받되 다음처럼 처리합니다.
> - `S,<tilt>`: 틸트만 `<tilt>`로 옮깁니다. 팬은 Pi가 돌립니다.
> - `G,<az>,<el>`: `<el>`만 사용합니다. 틸트가 도착하면 `D`를 보냅니다.
> - `A,<dpan>,<dtilt>`: `<dtilt>`만 사용합니다.
> - `P,<pan>,<tilt>`: `<pan>` 자리는 아무 값(예: 0)이나 보내도 됩니다. Pi는 `<tilt>`만 씁니다.
> - `U`, `F`, `H`는 그대로 처리합니다.

## 1. 통신 규칙

| 항목 | 값 |
|---|---|
| 연결 | USB 시리얼 (`/dev/ttyACM0` 등) |
| 속도 | 115200 baud (`SERIAL_BAUD`와 같게) |
| 형식 | ASCII 한 줄 = 메시지 하나, 끝은 `\n` |
| 구분자 | 쉼표 `,` (공백 없음) |
| 숫자 | 소수점 둘째 자리까지 (예: `G,41.50,-8.00`) |
| 각도 단위 | 도(°) |
| 각도 부호 | 팬: **오른쪽 +**, 틸트: **위쪽 +** |
| 팬 범위 | 0 ~ 360 (360을 넘으면 0으로 돌아감, 무한 회전) |

- 모르는 명령이나 깨진 줄은 **무시**합니다. 응답하지 않습니다.
- 포트를 열면 Arduino가 리셋되므로, Pi는 연결 후 2초 기다렸다가 명령을 보냅니다.
- 명령은 **언제든 새 명령으로 덮어쓸 수 있어야** 합니다. 예를 들어 `G`로 이동하는 중에 `H`나 다른 `G`가 오면 즉시 따릅니다.

## 2. Pi → Arduino 명령

| 명령 | 언제 보내나 | Arduino가 할 일 | 응답 |
|---|---|---|---|
| `S,<tilt>` | 스캔 시작, 줄 바꿀 때 | 틸트를 `<tilt>`로 옮기고, 팬을 **일정 속도로 계속 회전**. Pi가 `H`나 다른 명령을 보낼 때까지 계속 돎 | (`P`는 계속) |
| `G,<az>,<el>` | 목표 방향으로 갈 때, 발사 각도로 세울 때 | 팬을 `<az>`, 틸트를 `<el>`로 **최단 방향**으로 이동 후 정지·유지 | 둘 다 도착하면 **`D` 한 번** |
| `A,<dpan>,<dtilt>` | 미세 조준 (화면 보며 보정) | **현재 목표 각도**에 더해서 이동 (`목표 += d`) | 없음 |
| `U` | 거리 잴 때 (5번 연속) | 초음파 1회 측정 | **`R,<cm>`** |
| `F,<rpm>` | 발사 | 두 바퀴를 `<rpm>`으로 회전 → 둘 다 ±1% 이내에서 안정되면 **공 1개 투입** → 바퀴 정지 | 없음 |
| `H` | 스캔 끝, 종료 | 팬·틸트 정지 (그 자리 유지), 바퀴 정지 | 없음 |
| `T,<ax>,<ay>` | 고정 모드(`MODE="fixed"`) 매 프레임 | 목표 컵이 화면 중앙에서 떨어진 각도. 필요하면 사용 | 없음 |
| `N` | 고정 모드, 목표 없음 | (필요하면 사용) | 없음 |

### 세부 사항
- **`S` 스캔 속도**는 Pi의 `SCAN_DEG_PER_S`(기본 60°/s)와 같게 맞춥니다. `P`를 보내면 Pi가 실제 각도를 쓰므로 정확히 같을 필요는 없지만, 너무 빠르면 영상이 번집니다.
- **`G` 이동**: 팬은 359°→1°처럼 0°를 넘는 쪽이 가까우면 그쪽으로 돕니다. 틸트는 기계적 한계에서 자릅니다.
- **`D`는 `G`에만** 보냅니다. `A`, `S`에는 보내지 않습니다. 도착 판정은 오차 약 0.3° 이내를 권장합니다.
- **`A`는 누적**됩니다. 이동 중에 `A`가 연속으로 와도 목표에 계속 더합니다.
- **`U`**: 측정 실패(반사 없음)면 `R,0`을 보냅니다. Pi는 0 이하 값을 버립니다. Pi는 응답을 약 0.2초까지 기다립니다.
- **`F`**: 바퀴가 안정될 때까지 기다리는 동안에도 `P`는 계속 보냅니다. 발사 후 바퀴는 멈춥니다.

## 3. Arduino → Pi 응답

| 메시지 | 언제 | 내용 |
|---|---|---|
| `P,<pan>,<tilt>` | **항상, 50Hz 이상** (20ms마다) | 현재 실제 팬·틸트 각도 (엔코더/스텝 수 기준) |
| `D` | `G` 목표에 도착했을 때 한 번 | - |
| `R,<cm>` | `U`를 받을 때마다 | 초음파 거리(cm) |

- **`P`는 가장 중요합니다.** Pi는 사진이 찍힌 시각의 각도를 `P` 기록에서 보간해서 컵 위치를 계산합니다. `P`가 없으면 시간으로 추정하므로 정확도가 떨어지고, `D`도 없으면 시간 초과로만 다음 단계로 넘어갑니다.
- `P`는 회전 중에도, 멈춰 있을 때도 계속 보냅니다.

## 4. 발사 한 번의 전체 흐름

```
Pi                                   Arduino
S,-8.00   ───────────────▶  틸트 -8°, 팬 60°/s 회전 시작
          ◀───────────────  P,0.00,-8.00 / P,1.20,-8.00 / ... (50Hz)
(한 바퀴 끝)
S,8.00    ───────────────▶  틸트 8°로, 계속 회전
(두 바퀴 끝)
H         ───────────────▶  정지
G,41.50,-14.90 ──────────▶  목표 컵 방향으로 이동
          ◀───────────────  P ... / D
A,0.40,-0.20 ────────────▶  미세 보정 (오차 0.7° 미만이 될 때까지 반복)
U ×5      ───────────────▶  초음파 5회
          ◀───────────────  R,298.0 ×5
G,41.90,38.00 ───────────▶  발사 각도로 틸트 (계산된 값)
          ◀───────────────  D
F,3200.00 ───────────────▶  바퀴 3200rpm → 안정 → 공 투입 → 바퀴 정지
```

카메라가 발사대와 함께 움직이는 구조를 전제로 합니다(조준 = 카메라 중앙에 컵).

## 5. Arduino 스케치 뼈대

명령 해석까지만 들어 있습니다. `TODO` 부분에 모터·센서 코드를 넣으면 됩니다.

```cpp
// turics launcher - protocol skeleton (see docs/ARDUINO.md)
const float SCAN_DEG_PER_S = 60.0;
const unsigned long POSE_PERIOD_MS = 20;   // P at 50 Hz

float pan = 0, tilt = 0;          // current angles (deg) - update from encoders/steps
float goalPan = 0, goalTilt = 0;  // G / A target
bool scanning = false, moving = false;
char buf[48]; byte len = 0;
unsigned long lastPose = 0;

void setup() { Serial.begin(115200); }

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { buf[len] = 0; handle(buf); len = 0; }
    else if (c != '\r' && len < sizeof(buf) - 1) buf[len++] = c;
  }
  updateMotors();
  if (millis() - lastPose >= POSE_PERIOD_MS) {
    lastPose = millis();
    Serial.print("P,"); Serial.print(pan, 2); Serial.print(','); Serial.println(tilt, 2);
  }
}

void handle(char *s) {
  char cmd = s[0];
  float a = 0, b = 0;
  char *p = strchr(s, ',');
  if (p) { a = atof(p + 1); p = strchr(p + 1, ','); if (p) b = atof(p + 1); }
  switch (cmd) {
    case 'S': scanning = true;  moving = false; goalTilt = a; break;
    case 'G': scanning = false; moving = true;  goalPan = wrap360(a); goalTilt = b; break;
    case 'A': scanning = false; goalPan = wrap360(goalPan + a); goalTilt += b; break; // no D for A
    case 'U': Serial.print("R,"); Serial.println(readUltrasonicCm(), 1); break;
    case 'F': fire(a); break;
    case 'H': scanning = false; moving = false; stopAll(); break;
    case 'T': case 'N': break;   // fixed mode: use if needed
    default: break;              // unknown -> ignore
  }
}

void updateMotors() {
  // TODO: scanning -> pan at SCAN_DEG_PER_S, tilt toward goalTilt
  // TODO: otherwise -> move pan (shortest way) / tilt toward goalPan / goalTilt
  // TODO: update pan, tilt from the real motor position
  if (moving && fabs(angDiff(goalPan, pan)) < 0.3 && fabs(goalTilt - tilt) < 0.3) {
    moving = false;
    Serial.println("D");
  }
}

float readUltrasonicCm() { /* TODO: HC-SR04 etc. Return 0 on failure */ return 0; }
void fire(float rpm)     { /* TODO: spin both wheels to rpm, wait until stable (±1%), feed one ball, stop wheels */ }
void stopAll()           { /* TODO: stop pan/tilt (hold) and wheels */ }

float wrap360(float x) { x = fmod(x, 360.0); return x < 0 ? x + 360.0 : x; }
float angDiff(float a, float b) { float d = fmod(a - b + 540.0, 360.0) - 180.0; return d; }
```

## 6. 가짜 Arduino로 시험하기

`communicate.py`에서 다음과 같이 설정합니다.

```python
SERIAL_PORT = "sim"     # 가짜 Arduino
LINK_ECHO = True        # 보내는 명령을 터미널에 출력
SIM_DISTANCE_CM = 300.0 # 초음파가 돌려줄 거리
```

가짜 Arduino(`turics/transport.py`의 `SimTransport`)는 위 명세대로 동작합니다.
- 팬 120°/s, 틸트 60°/s 속도 제한으로 움직이고 `P`를 50Hz로 보냄
- `G` 도착 시 `D`, `U`에 `R,<거리±1cm>` 응답, `F`를 받으면 `[Sim] FIRE` 출력

**한계**: 카메라가 실제로 돌지는 않으므로 화면은 각도를 따라가지 않습니다. 그래서 미세 조준(AIM)은 보통 시간 초과로 끝납니다. 프로토콜 순서와 타이밍 확인용으로 쓰세요.

실제 Arduino를 연결한 뒤에는 `SERIAL_PORT`를 실제 포트로 바꾸기만 하면 됩니다.
