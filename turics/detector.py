"""Fast NCNN cup detector (raw-head export from tools/export_ncnn_fast.py).

* input size is free (multiple of 32); default 256x192 = camera 4:3, no padding
* BGR frame -> RGB, resize and /255 all done in C++ by ncnn.Mat.from_pixels_resize
* DFL decode only for anchors whose class logit passes the threshold
"""
import math
from pathlib import Path

import cv2
import ncnn
import numpy as np
import yaml


class FastDetector:
    def __init__(self, model_dir, in_w=256, in_h=192, conf=0.4, iou=0.45,
                 threads=4, max_det=10, int8=False):
        model_dir = Path(model_dir)
        meta = yaml.safe_load((model_dir / "metadata.yaml").read_text())
        if meta.get("format") != "raw_head":
            raise RuntimeError(f"{model_dir}: not a raw_head export")
        if in_w % 32 or in_h % 32:
            raise ValueError("input size must be a multiple of 32")
        self.names = meta["names"]
        self.nc = len(self.names)
        self.reg_max = meta["reg_max"]
        self.strides = meta["strides"]
        self.in_w, self.in_h = in_w, in_h
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.logit_thr = math.log(conf / (1 - conf))  # sigmoid(x) >= conf

        self.net = ncnn.Net()
        o = self.net.opt
        o.num_threads = threads
        o.use_vulkan_compute = False
        o.lightmode = True
        self.blob_alloc = ncnn.UnlockedPoolAllocator()
        self.ws_alloc = ncnn.PoolAllocator()
        o.blob_allocator = self.blob_alloc
        o.workspace_allocator = self.ws_alloc
        param = model_dir / ("model_int8.ncnn.param" if int8 else "model.ncnn.param")
        if self.net.load_param(str(param)) or \
           self.net.load_model(str(param.with_suffix(".bin"))):
            raise RuntimeError(f"failed to load {param}")

        self._bins = np.arange(self.reg_max, dtype=np.float32)
        self._grids = {}

    def _grid(self, h, w, stride):
        key = (h, w, stride)
        if key not in self._grids:
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            self._grids[key] = (xs.ravel() + 0.5, ys.ravel() + 0.5)
        return self._grids[key]

    def infer(self, frame_bgr):
        """frame_bgr: HxWx3 uint8 (picamera2 'RGB888' is BGR in memory)."""
        fh, fw = frame_bgr.shape[:2]
        mat = ncnn.Mat.from_pixels_resize(
            frame_bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, fw, fh, self.in_w, self.in_h)
        mat.substract_mean_normalize([], [1 / 255.0] * 3)
        ex = self.net.create_extractor()
        ex.input("in0", mat)
        outs = []
        for i in range(len(self.strides)):
            ret, m = ex.extract(f"out{i}")
            if ret:
                raise RuntimeError(f"extract out{i}: {ret}")
            outs.append(np.array(m))
        return outs, fw / self.in_w, fh / self.in_h

    def decode(self, outs, sx, sy):
        rm = self.reg_max
        boxes, scores, classes = [], [], []
        for out, stride in zip(outs, self.strides):
            c, h, w = out.shape
            out = out.reshape(c, h * w)
            cls_logit = out[4 * rm:]
            best = cls_logit.max(0) if self.nc > 1 else cls_logit[0]
            idx = np.flatnonzero(best >= self.logit_thr)
            if idx.size == 0:
                continue
            gx, gy = self._grid(h, w, stride)
            d = out[:4 * rm, idx].reshape(4, rm, -1)
            d = np.exp(d - d.max(1, keepdims=True))
            dist = (d * self._bins[None, :, None]).sum(1) / d.sum(1)  # 4 x n (l,t,r,b)
            cx, cy = gx[idx], gy[idx]
            x1 = (cx - dist[0]) * stride * sx
            y1 = (cy - dist[1]) * stride * sy
            x2 = (cx + dist[2]) * stride * sx
            y2 = (cy + dist[3]) * stride * sy
            boxes.append(np.stack([x1, y1, x2 - x1, y2 - y1], 1))
            scores.append(1 / (1 + np.exp(-best[idx])))
            classes.append(cls_logit[:, idx].argmax(0) if self.nc > 1 else np.zeros(idx.size, int))
        if not boxes:
            return []
        boxes = np.concatenate(boxes)
        scores = np.concatenate(scores)
        classes = np.concatenate(classes)
        keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(), classes.tolist(),
                                       self.conf, self.iou)
        keep = np.asarray(keep, dtype=int).reshape(-1)[: self.max_det]
        dets = []
        for i in keep:
            x, y, w, h = boxes[i]
            dets.append({
                "xyxy": (int(x), int(y), int(x + w), int(y + h)),
                "center": (float(x + w / 2), float(y + h / 2)),
                "conf": float(scores[i]),
                "cls": int(classes[i]),
            })
        return dets

    def __call__(self, frame_bgr):
        outs, sx, sy = self.infer(frame_bgr)
        return self.decode(outs, sx, sy)
