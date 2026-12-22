# 에이전트 작업 지침

Raspberry Pi 4 카메라로 컵을 찾아 탁구공을 쏘는 장치의 코드입니다. 이 문서는 이 저장소에서
일하는 AI 에이전트용입니다. 사용자에게는 한국어 존댓말로 답하세요.

## 지금 할 일: 시험 사진 찍기

목적: 실제 카메라 환경에서 거리별 컵 인식률을 재기 위한 사진 모으기.
**사진은 Pi에서만 찍을 수 있고, 컵을 놓고 옮기는 일은 사람이 합니다.**
단계마다 사람에게 준비를 부탁하고, 준비됐다는 답을 받은 뒤 명령을 실행하세요.

### 1. 준비 확인

```bash
cd ~/turics_bench && git status -s && git branch --show-current
pgrep -af "communicate.py|test_sim.py|bench_cam.py"
python3 -c "import cv2, picamera2; print('ok')"
df -h .
```

- 저장소 위치가 다르면 그 폴더에서 실행합니다. 브랜치는 `pi-merge`여야 합니다.
- 수정된 파일이 없으면 `git pull --ff-only`. 있으면 지우거나 되돌리지 말고 사람에게 알리세요.
- 카메라를 쓰는 프로그램이 떠 있으면 직접 끄지 말고 사람에게 꺼 달라고 하세요.
- `cv2`나 `picamera2`가 없다고 나오면 가상환경이 켜져 있는지 먼저 봅니다(`which python3`).
  시스템 파이썬에 설치하는 명령은 `README_pi.md`에 있습니다. 설치 전에 사람에게 확인받으세요.

### 2. 1m를 5장만 시험 촬영

사람에게 부탁할 것: "컵 하나를 카메라에서 줄자로 잰 1m 거리에, 화면 안에 보이게 놓아 주세요."

```bash
python3 tools/capture_set.py --dist 1 --n 5 --out pi_test
```

`pi_test/d1m/images`의 사진을 열어 확인합니다: 컵이 화면 안에 있는지, 초점과 밝기가 괜찮은지,
파랑과 빨강이 뒤바뀌지 않았는지. 사진을 볼 수 없으면 사람에게 확인을 부탁하세요.
문제가 있으면 여기서 멈추고 알립니다. 시험 사진은 `pi_real`에 섞지 않습니다.

### 3. 본 촬영

| 순서 | 사람이 할 일 | 명령 |
|---|---|---|
| 1 | 컵 하나를 1m에 | `python3 tools/capture_set.py --dist 1` |
| 2 | 컵 하나를 2m에 | `python3 tools/capture_set.py --dist 2` |
| 3 | 컵 하나를 3m에 | `python3 tools/capture_set.py --dist 3` |
| 4 | 컵을 모두 치우기 | `python3 tools/capture_set.py --neg --n 50` |

- 실행 5초 뒤부터 1.5초 간격으로 30장(약 50초), 4번은 50장(약 80초). 명령 제한 시간을 3분 이상으로 두세요.
- 찍히는 동안 사람이 컵의 좌우 위치, 방향, 배경을 조금씩 바꿔야 합니다. **거리는 유지**합니다.
  더 천천히 하려면 `--every 4`.
- 화면의 컵 수가 하나가 아니면 `--cups 2`처럼 실제 개수를 적습니다.
- `<- very dark`가 나오면 조명을 부탁하고 다시 찍습니다.
- 노출이나 렌즈 범위는 `communicate.py`에서 읽어 옵니다. **사진을 잘 나오게 하려고 바꾸지 마세요.**
  실제 동작과 같은 조건이어야 시험이 됩니다.

### 4. 확인과 전달

```bash
for d in pi_real/*/; do echo "$d $(ls "$d/images" | wc -l)"; done
```

`d1m`, `d2m`, `d3m`은 30장 이상, `neg`는 50장 이상이면 완료입니다.
같은 명령을 다시 실행하면 사진이 **추가**됩니다. 잘못 찍은 사진은 직접 지우지 말고
폴더와 파일 이름을 사람에게 알리세요.

사람이 `pi_real` 폴더를 통째로 학습용 PC로 옮깁니다. 라벨링과 채점은 PC에서 합니다
(`tools/label_pi_real.py`, `tools/eval_pi.py`, 사용법은 `README_pi.md` 맨 아래). `meta.json`도 꼭 함께 옮겨야 합니다.

마지막 보고에 넣을 것: 거리별 장수, 컵 종류와 색, 장소와 조명, 오류나 다시 찍은 내용.

## 지켜야 할 것

- **모터가 움직이는 명령은 사람이 장치 옆에서 허락한 뒤에만** 실행합니다.
  `communicate.py`, `tools/pan_test.py`, 그리고 **`test_sim.sh`도 해당합니다.** `test_sim.sh`는 아두이노만
  가짜이고, `PAN_ON_PI = True`이면 실제 팬 모터에 신호를 보냅니다.
- `communicate.py`를 `import` 하지 마세요. 불러오는 순간 카메라와 모터가 켜집니다.
- **이 저장소는 공개입니다.** `pi_real/` 사진은 git에 올리지 마세요(`.gitignore`에 있음).
  `pi_test/`도 마찬가지입니다. 비밀번호, 주소, 사람 얼굴이 나온 사진도 올리지 않습니다.
- 커밋과 푸시는 사람이 요청할 때만 합니다. `main`에 직접 푸시하지 않습니다.
- `communicate.py`의 `[입력]` 값은 실제 장비를 재서 넣는 값입니다. 추측해서 바꾸지 마세요.
- 해 보지 않은 것을 됐다고 보고하지 마세요. `capture_set.py`는 PC에서 가짜 카메라로만
  시험했고 실제 Pi에서는 아직 돌려 보지 않았습니다. 오류가 나면 메시지 원문을 그대로 전달하세요.

## 알아 둘 값

- 카메라 `SENSOR_SIZE` 640x480 crop, 시야각 26.5° x 20°, 노출 4000us, 60fps
- 모델 `yolo11n_cup_ncnn_model`(컵 한 종류), 입력 256x192, `CONF = 0.40`
- `NCNN_THREADS = 3`: Pi 4 실측 약 50ms. 4개로 하면 약 290ms로 오히려 느립니다.

## 파일 안내

| 파일 | 내용 |
|---|---|
| `communicate.py` | 본 프로그램. 설정은 맨 위에 모여 있음 |
| `turics/` | 탐지, 스캔, 조준, 탄도, 통신, 팬 모터 |
| `tools/capture_set.py` | 시험 사진 촬영 |
| `tools/label_pi_real.py`, `tools/eval_pi.py` | PC용. 시험 사진 라벨링, 거리별 채점 |
| `tools/train_big.py`, `tools/make_pi_sim.py`, `tools/make_clean_eval.py`, `tools/eval_ncnn.py` | PC용. 학습과 평가셋 만들기 |
| `tools/bench_pi.py`, `tools/bench_cam.py` | 추론 속도, 카메라 포함 지연 측정 |
| `README_pi.md` | Pi 설치와 실행 |
| `docs/ARDUINO.md` | Pi와 아두이노 사이의 통신 규칙 |
| `docs/PAN_STEPPER.md` | 팬 모터 배선 |
