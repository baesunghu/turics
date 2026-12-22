# Pi 배포 폴더 (baesunghu 브랜치 + nemong 캡처 스레드)

Pi로 옮기기:
    scp -r <이 저장소 폴더> pi@<Pi주소>:~/turics

Pi에서 (처음 한 번):
    sudo apt install -y python3-picamera2 python3-opencv python3-flask python3-yaml python3-serial
    pip install --break-system-packages ncnn

실행 전 communicate.py 에서 [입력] 표시된 값 확인:
    SERIAL_PORT (ls /dev/ttyACM* /dev/ttyUSB*), MODE ("fixed" 또는 "scan")

실행:
    cd ~/turics && python3 communicate.py
    브라우저에서 http://<Pi주소>:5000

새로 학습한 모델로 바꿀 때: 학습 키트의 out/yolo11n_cup_ncnn_model/ 을
이 폴더의 yolo11n_cup_ncnn_model/ 에 덮어쓰기.

## 컵 모델 (2026-12-23 교체)
yolo11n_cup_ncnn_model/ : COCO + Open Images + Objects365 컵 사진 177,694장으로 다시 학습한 모델.
구조와 입력 크기(256x192)는 그대로라 속도는 이전과 같음 (PC 측정). 이전 모델은 git 기록에 있음.

모의 시험(tools/make_pi_sim.py)에서 컵을 찾은 비율, CONF 0.40:

| 거리 | 1m | 2m | 3m | 4m | 5m | 7m | 컵 없는 화면 오탐 |
|---|---|---|---|---|---|---|---|
| 이전 | 60.7% | 25.3% | 12.7% | 4.7% | 0.7% | 0.0% | 1.2% |
| 새 모델 | 72.0% | 47.3% | 34.7% | 20.0% | 14.0% | 8.7% | 4.5% |

- 오탐도 늘었음. 엉뚱한 것을 자주 잡으면 communicate.py 의 CONF 를 0.5~0.55 로 올릴 것.
- 공개 사진을 Pi 화면처럼 만든 시험이라 실제 인식률과 다를 수 있음. 실제 값은 아래 시험 사진으로 잴 것.

## ReLU 모델 (2026-12-15 학습, 실험용)
yolo11n_cup_relu_ncnn_model/ : PC에서는 SiLU보다 약간 빠르지만 정확도는 낮음 (AP50 0.228 vs 0.287).
점수가 낮게 나오므로 쓰려면 communicate.py 의 CONF 를 0.25 정도로 낮출 것.
시험: communicate.py 의 MODEL_DIR = "yolo11n_cup_relu_ncnn_model"

## Pi에서 두 모델 속도 비교
    cd ~/turics && sh bench_models.sh
SiLU(기본) / ReLU(실험용)를 입력 크기 3종, 스레드 4/3개로 측정.
communicate.py 는 끄고 실행. 마지막 줄 throttled 가 0x0 이 아니면 발열·전원 부족으로 느려진 결과.

## 카메라 읽는 방식 (communicate.py 의 CAPTURE_MODE)
- "sequential" (기본): 새 사진이 찍히면 바로 추론. 지연이 가장 짧음.
- "threaded": 별도 스레드가 계속 받아 두고 최신 사진 사용 (nemong0428 방식). FPS는 높지만
  PC 시뮬레이션에서 지연이 8~11ms 늘었음. 조준에는 지연이 중요하므로 기본은 sequential.

## 시험 사진 찍기 (실제 환경 인식률 측정용)
거리를 재 둔 컵 사진을 모으는 도구: tools/capture_set.py
렌즈 범위와 노출은 communicate.py 의 설정을 그대로 읽어 씀.
communicate.py 는 끄고 실행 (카메라는 한 프로그램만 열 수 있음).

최신 코드 받기 (저장소를 ~/turics_bench 에 받은 경우):
    cd ~/turics_bench && git checkout pi-merge && git pull

컵을 카메라에서 줄자로 잰 거리에 하나 두고, 거리마다 한 번씩 실행:
    python3 tools/capture_set.py --dist 1
    python3 tools/capture_set.py --dist 2
    python3 tools/capture_set.py --dist 3

컵을 치우고 (오탐 측정용):
    python3 tools/capture_set.py --neg --n 50

- 실행하고 5초 뒤부터 1.5초 간격으로 30장. 장수는 --n, 간격(초)은 --every, 첫 장까지 대기(초)는 --delay.
- 화면에 컵이 2개면 --cups 2 를 붙일 것. 실제 개수와 다르면 PC에서 라벨을 다시 확인해야 함.
- 사진 사이에 컵 위치·방향·배경을 조금씩 바꿀 것. 같은 사진 30장은 의미가 적음.
- "very dark" 가 나오면 조명을 켜거나 더 밝은 곳에서 다시 찍을 것.
- 같은 명령을 다시 실행하면 기존 사진에 추가됨. Ctrl+C 로 멈춰도 찍은 사진은 남음.

저장 위치: pi_real/d1m, d2m, d3m, neg (각각 images/ 와 meta.json). git 에는 올라가지 않음.
다 찍으면 pi_real 폴더를 통째로 PC로 복사. PC에서 실행하는 예:
    scp -r pi@<Pi주소>:~/turics_bench/pi_real .

PC에서 라벨링과 채점 (pip install ultralytics ncnn opencv-python):
    python tools/label_pi_real.py pi_real          # 자동 라벨. 컵 수가 안 맞는 사진을 알려 줌
    python tools/label_pi_real.py pi_real --fix    # 그 사진만 직접 네모 그리기
    python tools/eval_pi.py pi_real yolo11n_cup_ncnn_model
