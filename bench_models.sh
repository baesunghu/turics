#!/bin/sh
# Pi에서 SiLU / ReLU 컵 모델 추론 속도 비교 (카메라 불필요)
#   cd ~/turics && sh bench_models.sh
# communicate.py 가 실행 중이면 먼저 끄고 측정할 것 (CPU 를 나눠 써서 느리게 나옴)
cd "$(dirname "$0")" || exit 1
echo "CPU temp: $(vcgencmd measure_temp 2>/dev/null || echo n/a)"
for m in yolo11n_cup_ncnn_model yolo11n_cup_relu_ncnn_model; do
  for t in 4 3; do
    echo "== $m  threads=$t"
    python3 tools/bench_pi.py --model "$m" --sizes 256x192 224x160 320x256 --threads "$t" -n 200
  done
done
echo "CPU temp: $(vcgencmd measure_temp 2>/dev/null || echo n/a)"
echo "throttled: $(vcgencmd get_throttled 2>/dev/null || echo n/a)  (0x0 이 아니면 발열/전원 때문에 느려진 것)"
