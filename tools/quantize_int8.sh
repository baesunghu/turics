#!/usr/bin/env bash
# INT8-quantise the cup model ON THE PI (needs ncnn tools: ncnn2table, ncnn2int8).
# ReLU activations fuse into ncnn's int8 conv (no dequant/requant per layer),
# which is where most of the int8 gain on Cortex-A72 comes from.
#   bash tools/quantize_int8.sh yolo11n_cup_ncnn_model calibration/images
set -euo pipefail
M=${1:-yolo11n_cup_ncnn_model}
IMGS=${2:-calibration/images}
find "$IMGS" -type f \( -name '*.jpg' -o -name '*.png' \) > "$M/calib.list"
ncnn-optimize "$M/model.ncnn.param" "$M/model.ncnn.bin" "$M/opt.param" "$M/opt.bin" 0 2>/dev/null \
  || ncnnoptimize "$M/model.ncnn.param" "$M/model.ncnn.bin" "$M/opt.param" "$M/opt.bin" 0
ncnn2table "$M/opt.param" "$M/opt.bin" "$M/calib.list" "$M/model.table" \
  mean=[0,0,0] norm=[0.003921569,0.003921569,0.003921569] shape=[256,192,3] pixel=RGB thread=4 method=kl
ncnn2int8 "$M/opt.param" "$M/opt.bin" "$M/model_int8.ncnn.param" "$M/model_int8.ncnn.bin" "$M/model.table"
echo "done -> $M/model_int8.ncnn.{param,bin}  (set USE_INT8=True in communicate.py)"
