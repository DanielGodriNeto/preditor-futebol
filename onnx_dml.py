"""Detector YOLO em ONNX Runtime (DirectML) para GPU sem CUDA, como a AMD RX 7600."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv
from ultralytics import YOLO

PROVIDERS = ["DmlExecutionProvider", "CPUExecutionProvider"]
IOU = 0.7


def export_onnx(weights: str, imgsz: int) -> str:
    """Exporta os pesos .pt para .onnx (tamanho fixo) se ainda nao existir."""
    target = Path(weights).with_suffix(".onnx")
    if not target.exists():
        YOLO(weights).export(format="onnx", imgsz=imgsz, opset=17, dynamic=False)
    return str(target)


def letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = frame.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad = ((size - nw) // 2, (size - nh) // 2)
    canvas[pad[1]:pad[1] + nh, pad[0]:pad[0] + nw] = resized
    return canvas, scale, pad


class OnnxDmlDetector:
    def __init__(self, onnx_path: str, imgsz: int, classes: list[int], conf: float) -> None:
        self.session = ort.InferenceSession(onnx_path, providers=PROVIDERS)
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz, self.classes, self.conf = imgsz, classes, conf

    @property
    def providers(self) -> list[str]:
        return self.session.get_providers()

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        canvas, scale, pad = letterbox(frame, self.imgsz)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = self.session.run(None, {self.input_name: np.ascontiguousarray(blob)})[0][0].T
        return self._decode(raw, scale, pad, frame.shape[:2])

    def _decode(self, raw: np.ndarray, scale: float, pad: tuple[int, int], shape: tuple[int, int]) -> sv.Detections:
        scores = raw[:, 4:][:, self.classes]
        best = scores.argmax(axis=1)
        conf = scores[np.arange(len(scores)), best]
        keep = conf >= self.conf
        boxes, conf, best = raw[keep, :4], conf[keep], best[keep]
        if not len(boxes):
            return sv.Detections.empty()
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], axis=1)
        xyxy = (xyxy - np.array([pad[0], pad[1], pad[0], pad[1]])) / scale
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, shape[1])
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, shape[0])
        cls = np.array(self.classes)[best]
        det = sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls)
        return det.with_nms(threshold=IOU, class_agnostic=False)
