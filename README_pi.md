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
