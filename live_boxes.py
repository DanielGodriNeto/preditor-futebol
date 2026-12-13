"""Prova de conceito: caixas + IDs de rastreamento de jogadores em transmissao de futebol."""
import argparse
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import cv2
import mss
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker
from ultralytics import YOLO

from onnx_dml import OnnxDmlDetector, export_onnx

CLASSES = [0, 32]  # person, sports ball


@dataclass
class Stats:
    detect_time: float = 0.0
    detect_calls: int = 0
    frames: int = 0
    loop_time: float = 0.0
    ids: set[int] = field(default_factory=set)


def parse_region(text: str) -> dict[str, int]:
    x, y, w, h = (int(v) for v in text.split(","))
    return {"left": x, "top": y, "width": w, "height": h}


def screen_frames(region: str | None) -> Iterator[np.ndarray]:
    with mss.MSS() as sct:
        area = parse_region(region) if region else sct.monitors[1]
        while True:
            yield cv2.cvtColor(np.asarray(sct.grab(area)), cv2.COLOR_BGRA2BGR)


def file_frames(source: str) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(source)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


CONF = 0.15


def make_detector(args: argparse.Namespace) -> Callable[[np.ndarray], sv.Detections]:
    if args.backend == "onnx-dml":
        onnx = OnnxDmlDetector(export_onnx(args.model, args.imgsz), args.imgsz, CLASSES, CONF)
        print(f"providers={onnx.providers}")
        return onnx
    model = YOLO(args.model)

    def torch_detect(frame: np.ndarray) -> sv.Detections:
        result = model.predict(frame, imgsz=args.imgsz, classes=CLASSES, conf=CONF, verbose=False)[0]
        return sv.Detections.from_ultralytics(result)

    return torch_detect


def keep_tracked(det: sv.Detections) -> sv.Detections:
    return det[det.tracker_id >= 0]


def ids_of(det: sv.Detections) -> list[int]:
    return [] if det.tracker_id is None else [int(i) for i in det.tracker_id]


def annotate(frame: np.ndarray, det: sv.Detections, fps: float) -> np.ndarray:
    labels = [f"#{tid}" for tid in ids_of(det)]
    out = sv.BoxAnnotator().annotate(frame.copy(), det)
    out = sv.LabelAnnotator().annotate(out, det, labels=labels)
    cv2.putText(out, f"FPS {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return out


def open_writer(path: str, frame: np.ndarray, fps: float) -> cv2.VideoWriter:
    h, w = frame.shape[:2]
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))


def run(args: argparse.Namespace) -> Stats:
    detect = make_detector(args)
    tracker = ByteTrackTracker(track_activation_threshold=0.25, high_conf_det_threshold=0.3)
    frames = screen_frames(args.region) if args.source == "screen" else file_frames(args.source)
    stats, writer, det, fps = Stats(), None, sv.Detections.empty(), 0.0
    start = time.perf_counter()
    for frame in frames:
        t0 = time.perf_counter()
        if stats.frames % args.every == 0:
            t1 = time.perf_counter()
            det = keep_tracked(tracker.update(detect(frame)))
            stats.detect_time += time.perf_counter() - t1
            stats.detect_calls += 1
        stats.ids.update(ids_of(det))
        out = annotate(frame, det, fps)
        if args.out:
            writer = writer or open_writer(args.out, out, args.out_fps)
            writer.write(out)
        if args.show:
            cv2.imshow("live_boxes", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        stats.frames += 1
        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        if args.max_frames and stats.frames >= args.max_frames:
            break
    stats.loop_time = time.perf_counter() - start
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    return stats


def report(stats: Stats) -> None:
    det_fps = stats.detect_calls / stats.detect_time if stats.detect_time else 0.0
    loop_fps = stats.frames / stats.loop_time if stats.loop_time else 0.0
    print(f"frames={stats.frames} detect_fps={det_fps:.2f} loop_fps={loop_fps:.2f} tracked_ids={len(stats.ids)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="'screen', arquivo ou URL")
    p.add_argument("--region", help="x,y,w,h (so com --source screen)")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--backend", choices=["torch", "onnx-dml"], default="torch", help="onnx-dml = GPU via DirectML")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--every", type=int, default=2, help="detectar a cada N quadros")
    p.add_argument("--show", action="store_true", help="abre janela cv2")
    p.add_argument("--out", help="grava video anotado (mp4)")
    p.add_argument("--out-fps", type=float, default=25.0)
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    report(run(parse_args()))
