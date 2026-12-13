"""Prova de conceito: caixas + IDs de rastreamento de jogadores em transmissao de futebol."""
import argparse
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import cv2
import mss
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker
from ultralytics import YOLO

from onnx_dml import IOU, OnnxDmlDetector, export_onnx

CLASSES = [0, 32]  # person, sports ball


@dataclass
class Stats:
    detect_time: float = 0.0
    detect_calls: int = 0
    frames: int = 0
    loop_time: float = 0.0
    ids: set[int] = field(default_factory=set)
    dropped: int = 0
    latency: float = 0.0
    stages: dict[str, float] = field(default_factory=dict)


@contextmanager
def timed(stats: Stats, stage: str) -> Iterator[None]:
    t = time.perf_counter()
    try:
        yield
    finally:
        stats.stages[stage] = stats.stages.get(stage, 0.0) + time.perf_counter() - t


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


YT_FORMAT = "bv*[height<=720][vcodec^=avc1]/b[height<=720]/best"  # so video, h264 (cv2 decodifica)
LIVE_PREFIXES = ("rtsp://", "rtmp://")


def resolve_yt(url: str) -> tuple[str, bool]:
    """Resolve a pagina (YouTube/Twitch/...) para (URL direta do stream, e_ao_vivo), com yt-dlp."""
    from yt_dlp import YoutubeDL  # import tardio: so quem usa yt: precisa do pacote

    with YoutubeDL({"format": YT_FORMAT, "quiet": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return info["url"], bool(info.get("is_live"))


def resolve_source(source: str, force_live: bool) -> tuple[str | int, bool]:
    """Devolve (alvo do cv2, ler_em_thread). Video gravado (yt: de VOD, arquivo) nao descarta quadros."""
    if source.startswith("cam:"):
        return int(source[4:]), True
    if source.startswith("yt:"):
        url, live = resolve_yt(source[3:])
        return url, live or force_live
    live = force_live or source.startswith(LIVE_PREFIXES) or ".m3u8" in source
    return source, live


def is_hls(source: str) -> bool:
    return source.startswith("yt:") or ".m3u8" in source


def open_capture(target: str | int) -> cv2.VideoCapture:
    return cv2.VideoCapture(target, cv2.CAP_DSHOW) if isinstance(target, int) else cv2.VideoCapture(target)


class LatestFrameReader:
    """Le a fonte numa thread e guarda so o quadro mais recente (descarta os velhos).

    Com `paced_fps` (HLS), o OpenCV entrega um segmento de ~5 s de uma vez e depois para: descartar
    quadros perde quase tudo. Entao a leitora espera o consumo e pula quadros por decimacao (grab).
    """

    def __init__(self, cap: cv2.VideoCapture, paced_fps: float = 0.0) -> None:
        self.cap = cap
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        self.stride = max(1, int(src_fps // paced_fps)) if paced_fps and src_fps > 0 else 1
        self.paced = paced_fps > 0
        self.cond = threading.Condition()
        self.frame: np.ndarray | None = None
        self.stamp = 0.0
        self.seq = 0
        self.dropped = 0
        self.ended = False
        self.latency = 0.0
        self.stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _read(self) -> tuple[bool, np.ndarray | None]:
        for _ in range(self.stride - 1):
            if not self.cap.grab():
                return False, None
        return self.cap.read()

    def _loop(self) -> None:
        while not self.stop:
            ok, frame = self._read()
            with self.cond:
                if not ok:
                    self.ended = True
                    self.cond.notify_all()
                    return
                if self.frame is not None:
                    self.dropped += 1
                self.frame, self.stamp, self.seq = frame, time.perf_counter(), self.seq + 1
                self.cond.notify_all()
                while self.paced and self.frame is not None and not self.stop:
                    self.cond.wait(0.05)

    def get(self) -> tuple[np.ndarray, float] | None:
        """Bloqueia ate haver quadro novo. Devolve (quadro, idade em s) ou None no fim."""
        with self.cond:
            while self.frame is None and not self.ended:
                self.cond.wait(0.5)
            if self.frame is None:
                return None
            frame, stamp, self.frame = self.frame, self.stamp, None
            self.cond.notify_all()
            return frame, time.perf_counter() - stamp

    def __iter__(self) -> Iterator[np.ndarray]:
        try:
            while (item := self.get()) is not None:
                self.latency = item[1]
                yield item[0]
        finally:
            self.stop = True
            self.thread.join(timeout=2)
            self.cap.release()


CONF = 0.15
LOG_EVERY_S = 5.0


def make_detector(args: argparse.Namespace) -> Callable[[np.ndarray], sv.Detections]:
    if args.backend == "onnx-dml":
        onnx = OnnxDmlDetector(export_onnx(args.model, args.imgsz), args.imgsz, CLASSES, CONF)
        print(f"providers={onnx.providers}")
        return onnx
    model = YOLO(args.model)

    def torch_detect(frame: np.ndarray) -> sv.Detections:
        result = model.predict(frame, imgsz=args.imgsz, classes=CLASSES, conf=CONF, iou=IOU, verbose=False)[0]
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
    reader = None
    if args.source == "screen":
        frames = screen_frames(args.region)
    else:
        target, threaded = resolve_source(args.source, args.live)
        if threaded:
            reader = LatestFrameReader(open_capture(target), args.live_fps if is_hls(args.source) else 0.0)
            frames = iter(reader)
        else:
            frames = file_frames(str(target))
    stats, writer, det, fps = Stats(), None, sv.Detections.empty(), 0.0
    start = last_log = time.perf_counter()
    log_frames = 0
    while True:
        with timed(stats, "read"):
            frame = next(frames, None)
        if frame is None:
            break
        t0 = time.perf_counter()
        if stats.frames % args.every == 0:
            t1 = time.perf_counter()
            with timed(stats, "detect"):
                found = detect(frame)
            with timed(stats, "track"):
                det = keep_tracked(tracker.update(found))
            stats.detect_time += time.perf_counter() - t1
            stats.detect_calls += 1
        stats.ids.update(ids_of(det))
        with timed(stats, "annotate"):
            out = annotate(frame, det, fps)
        if args.out:
            with timed(stats, "write"):
                writer = writer or open_writer(args.out, out, args.out_fps)
                writer.write(out)
        if args.show:
            cv2.imshow("live_boxes", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        stats.frames += 1
        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        if reader and time.perf_counter() - last_log >= LOG_EVERY_S:
            now = time.perf_counter()
            wall_fps = (stats.frames - log_frames) / (now - last_log)
            last_log, log_frames = now, stats.frames
            print(f"fps={wall_fps:.1f} latency_ms={reader.latency * 1000:.0f} dropped={reader.dropped}", flush=True)
        if args.max_frames and stats.frames >= args.max_frames:
            break
    stats.loop_time = time.perf_counter() - start
    if reader:
        stats.dropped, stats.latency = reader.dropped, reader.latency
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    return stats


def report(stats: Stats, profile: bool = False) -> None:
    det_fps = stats.detect_calls / stats.detect_time if stats.detect_time else 0.0
    loop_fps = stats.frames / stats.loop_time if stats.loop_time else 0.0
    print(f"frames={stats.frames} detect_fps={det_fps:.2f} loop_fps={loop_fps:.2f} tracked_ids={len(stats.ids)}")
    if profile:
        print("stage_ms_per_frame " + " ".join(f"{k}={v / stats.frames * 1000:.1f}" for k, v in stats.stages.items()))
    if stats.dropped or stats.latency:
        print(f"dropped_frames={stats.dropped} last_latency_ms={stats.latency * 1000:.0f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="'screen', arquivo, URL (http/rtsp/HLS), 'cam:N' (OBS Virtual Camera) ou 'yt:<url>' (YouTube/Twitch via yt-dlp)")
    p.add_argument("--live", action="store_true", help="forca leitura em thread que descarta quadros velhos (automatico em cam:, yt: ao vivo, rtsp, m3u8)")
    p.add_argument("--live-fps", type=float, default=30.0, help="alvo de quadros/s em HLS (yt:, .m3u8): decima a fonte (ex.: 60 -> 30) e nao descarta em rajadas")
    p.add_argument("--profile", action="store_true", help="imprime o tempo medio por etapa (leitura, deteccao, tracker, anotacao, gravacao)")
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
    cli = parse_args()
    report(run(cli), cli.profile)
