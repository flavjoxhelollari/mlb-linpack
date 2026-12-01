"""YOLO11 post-processing for the accuracy runs (block 8), numpy only, as Ultralytics' validator does it:
confidence 0.001, every class above it kept for each anchor (multi-label), class-wise NMS at IoU 0.7 (at most
30,000 candidates in, at most 300 boxes out), boxes mapped back from the 640 x 640 letterbox to the original
image. Used on the board (raw TensorRT outputs -> COCO results) and on the PC (ONNX Runtime reference).

  python yolo_post.py RAW.f32 META.json OUT.json
RAW.f32: float32, one [84, 8400] network output per image, image after image (len(META["images"]) of them).
META: acc/coco_val_meta.json from prep_models.py: {"cat_ids": [80 COCO category ids in class order],
"images": [{"id", "w", "h", "gain", "pad_x", "pad_y"}, ...]}.
"""
import json
import os
import sys

import numpy as np

NO, ANCHORS = 84, 8400


def xywh2xyxy(b):
    out = np.empty_like(b)
    out[:, 0] = b[:, 0] - b[:, 2] / 2
    out[:, 1] = b[:, 1] - b[:, 3] / 2
    out[:, 2] = b[:, 0] + b[:, 2] / 2
    out[:, 3] = b[:, 1] + b[:, 3] / 2
    return out


def nms(boxes, scores, iou, max_keep):
    """Greedy NMS: indices kept, highest score first; a box goes when its IoU with a kept box is above iou."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size and len(keep) < max_keep:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        order = rest[inter / (areas[i] + areas[rest] - inter + 1e-9) <= iou]
    return np.array(keep, dtype=np.int64)


def image_detections(pred, img, cat_ids, conf=0.001, iou=0.7, max_det=300, max_nms=30000, max_wh=7680.0):
    """pred: [84, 8400] (cx, cy, w, h in letterbox pixels, then 80 class scores). COCO result dicts."""
    boxes = xywh2xyxy(np.asarray(pred[:4], dtype=np.float64).T)
    scores = np.asarray(pred[4:]).T
    a, c = np.nonzero(scores > conf)
    if a.size == 0:
        return []
    s = scores[a, c].astype(np.float64)
    b = boxes[a]
    if s.size > max_nms:
        top = np.argsort(-s, kind="stable")[:max_nms]
        c, s, b = c[top], s[top], b[top]
    keep = nms(b + c[:, None] * max_wh, s, iou, max_det)
    b, s, c = b[keep], s[keep], c[keep]
    b[:, [0, 2]] = np.clip((b[:, [0, 2]] - img["pad_x"]) / img["gain"], 0, img["w"])
    b[:, [1, 3]] = np.clip((b[:, [1, 3]] - img["pad_y"]) / img["gain"], 0, img["h"])
    return [{"image_id": img["id"], "category_id": int(cat_ids[k]),
             "bbox": [round(float(x1), 3), round(float(y1), 3), round(float(x2 - x1), 3), round(float(y2 - y1), 3)],
             "score": round(float(sc), 5)} for (x1, y1, x2, y2), sc, k in zip(b, s, c)]


def file_detections(raw_path, meta):
    imgs = meta["images"]
    want = len(imgs) * NO * ANCHORS * 4
    if os.path.getsize(raw_path) != want:
        raise ValueError(f"{raw_path}: {os.path.getsize(raw_path)} bytes, expected {want} ({len(imgs)} images)")
    raw = np.memmap(raw_path, dtype="<f4", mode="r", shape=(len(imgs), NO, ANCHORS))
    out = []
    for k, img in enumerate(imgs):
        out += image_detections(np.asarray(raw[k]), img, meta["cat_ids"])
    return out


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    with open(sys.argv[2]) as f:
        m = json.load(f)
    dets = file_detections(sys.argv[1], m)
    with open(sys.argv[3], "w") as f:
        json.dump(dets, f)
    print(f"{len(dets)} detections on {len(m['images'])} images -> {sys.argv[3]}")
