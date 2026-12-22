"""Local camera demo with independent capture and latest-frame inference."""

import argparse
import os
import psutil
import signal
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from edge.event_store import EventStore
from edge.metrics import RunMetrics

ROOT = Path(__file__).resolve().parent.parent
EVENT_CLASSES = {
    "bicycle", "motorcycle", "car", "bus", "train", "truck", "boat",
    "traffic light", "stop sign", "cell phone", "laptop", "tv", "keyboard",
    "mouse", "remote", "backpack", "handbag", "suitcase", "phone", "pen", "bag",
}


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    intersection = overlap(a, b)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(1, area_a + area_b - intersection)


class TargetVotes:
    def __init__(self):
        self.samples = deque(maxlen=5)
        self.box = None

    def update(self, box, matched):
        if box is None:
            self.samples.clear()
            self.box = None
            return False
        if self.box is not None and iou(self.box, box) < 0.25:
            self.samples.clear()
        self.box = box
        self.samples.append(matched)
        return matched and sum(self.samples) >= 3


def isolated_crop(frame, box, persons):
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2].copy()
    for other in persons:
        if other == box:
            continue
        left, top = max(x1, other[0]), max(y1, other[1])
        right, bottom = min(x2, other[2]), min(y2, other[3])
        if right > left and bottom > top:
            crop[top-y1:bottom-y1, left-x1:right-x1] = 0
    return crop


class Detector:
    def __init__(self, args):
        from ultralytics import YOLO, YOLOWorld
        from edge.face_matcher import FaceMatcher

        if Path(args.model).name.endswith("-world.pt"):
            self.model = YOLOWorld(args.model)
            self.model.set_classes(args.classes)
        else:
            self.model = YOLO(args.model)
        self.matcher = FaceMatcher(args.target, args.threshold) if args.target else None
        self.store = EventStore(ROOT / "events", ROOT / "cloud",
                                s3_bucket=getattr(args, "s3_bucket", None),
                                s3_prefix=getattr(args, "s3_prefix", ""))
        self.args = args
        self.votes = TargetVotes()
        self.counts = {}
        self.last_saved = {}
        self.last_cloud = float("-inf")
        self.frame_number = 0
        self.confirmed_box = None
        self.status = "Waiting for people" if self.matcher is None else "Waiting for target"
        self.metrics = None

    def process(self, frame):
        self.frame_number += 1
        now = time.monotonic()
        result = self.model(
            frame, conf=self.args.confidence, imgsz=self.args.image_size, verbose=False
        )[0]
        height, width = frame.shape[:2]
        persons, person_events, events = [], [], []
        for detection in result.boxes:
            label = self.model.names[int(detection.cls.item())]
            confidence = float(detection.conf.item())
            coords = detection.xyxy[0].tolist()
            box = (max(0, int(coords[0])), max(0, int(coords[1])),
                   min(width, int(coords[2])), min(height, int(coords[3])))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if label == "person":
                persons.append(box)
                person_events.append(("person", confidence, box))
            elif not self.args.no_events and (
                    label in EVENT_CLASSES or label in self.args.classes):
                events.append((label, confidence, box))

        if not persons:
            self.votes.update(None, False)
            self.confirmed_box = None
            self.status = "No people detected" if self.matcher is None else "Waiting for target"
        elif self.matcher is None:
            self.confirmed_box = None
            count = len(persons)
            self.status = f"Detected {count} {'person' if count == 1 else 'people'}"
        elif self.frame_number % self.args.face_interval == 0:
            self.confirmed_box = None
            candidates = []
            for box in persons:
                score = self.matcher.similarity(isolated_crop(frame, box, persons))
                if score is not None:
                    candidates.append((score, box))
            passing = [item for item in candidates if item[0] >= self.args.threshold]
            if len(passing) > 1:
                self.votes.update(None, False)
                self.status = "Ambiguous face match"
            elif candidates:
                score, box = max(candidates, key=lambda item: item[0])
                confirmed = self.votes.update(box, score >= self.args.threshold)
                self.status = "Target confirmed" if confirmed else "Checking faces"
                if confirmed:
                    self.confirmed_box = box
                    if now - self.last_cloud >= 1.0:
                        event = self.store.save(
                            "target", score, isolated_crop(frame, box, persons), cloud=True)
                        if self.metrics is not None:
                            self.metrics.record_cloud_bytes(
                                event["cloud_bytes"], event["cloud_backend"])
                        self.last_cloud = now
            else:
                self.votes.update(None, False)
                self.status = "No clear face"

        logged_events = events
        if not self.args.no_events:
            logged_events = events + person_events
        seen = {label for label, _, _ in logged_events}
        for label in list(self.counts):
            if label not in seen:
                del self.counts[label]
        for label in seen:
            self.counts[label] = self.counts.get(label, 0) + 1
            if self.counts[label] >= 3 and now - self.last_saved.get(label, float("-inf")) >= 5:
                _, confidence, box = max(
                    (item for item in logged_events if item[0] == label),
                    key=lambda item: item[1])
                x1, y1, x2, y2 = box
                self.store.save(label, confidence, frame[y1:y2, x1:x2])
                self.last_saved[label] = now
        return persons, events, self.confirmed_box, self.status


class LatestFrames:
    """Keep one pending frame so inference never builds a backlog."""

    def __init__(self):
        self.condition = threading.Condition()
        self.frame = None
        self.result = ([], [], None, "Starting")
        self.stopped = False
        self.error = None

    def submit(self, frame):
        with self.condition:
            self.frame = frame.copy()
            self.condition.notify()

    def run(self, detector, metrics=None):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.frame is not None)
                    if self.stopped:
                        return
                    frame, self.frame = self.frame, None
                started = time.perf_counter()
                result = detector.process(frame)
                if metrics is not None:
                    metrics.record_inference(time.perf_counter() - started)
                with self.condition:
                    self.result = result
        except Exception as error:
            with self.condition:
                self.error = error
                self.stopped = True

    def stop(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()


class VideoPacer:
    def __init__(self, fps):
        self.interval = 1 / fps if 1 <= fps <= 120 else 1 / 25
        self.next_frame_at = time.monotonic()

    def wait(self):
        self.next_frame_at += self.interval
        delay = self.next_frame_at - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next_frame_at = time.monotonic()


def draw_preview(frame, result):
    persons, events, confirmed_box, status = result
    preview = frame.copy()
    target = None
    if confirmed_box and persons:
        nearest = max(persons, key=lambda box: iou(confirmed_box, box))
        if iou(confirmed_box, nearest) >= 0.5:
            target = nearest
    for box in persons:
        x1, y1, x2, y2 = box
        color = (0, 200, 0) if box == target else (150, 150, 150)
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
        cv2.putText(preview, "Target" if box == target else "Person", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for label, confidence, box in events:
        x1, y1, x2, y2 = box
        cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.putText(preview, f"{label} {confidence:.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1, cv2.LINE_AA)
    cv2.putText(preview, status, (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return preview


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default=str(ROOT / "yolov8s.pt"))
    parser.add_argument("--target")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--face-interval", type=int, default=3)
    parser.add_argument("--no-events", "--no-electronics", dest="no_events", action="store_true")
    parser.add_argument("--preview-file", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--metrics-file", type=Path,
                        default=ROOT / "instance" / "web" / "metrics.json")
    parser.add_argument("--metrics-history", type=Path,
                        default=ROOT / "instance" / "web" / "metrics-history.jsonl")
    parser.add_argument("--experiment", default="demo")
    parser.add_argument("--condition", default="default")
    parser.add_argument("--s3-bucket")
    parser.add_argument("--s3-prefix", default="")
    parser.add_argument("--classes", default="person,cell phone,pen,bag,laptop,car")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--every-frame", action="store_true")
    args = parser.parse_args()
    if args.face_interval < 1:
        parser.error("--face-interval must be at least 1")
    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1.")
    if args.image_size < 32:
        parser.error("--image-size must be at least 32.")
    if args.every_frame and args.video is None:
        parser.error("--every-frame can only be used with --video.")
    args.classes = [label.strip() for label in args.classes.split(",") if label.strip()]
    if not args.classes or len(args.classes) > 20 or any(len(label) > 64 for label in args.classes):
        parser.error("--classes must contain between 1 and 20 labels, each at most 64 characters.")

    detector = Detector(args)
    cap = cv2.VideoCapture(str(args.video)) if args.video else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        source = str(args.video) if args.video else f"camera {args.camera}"
        raise RuntimeError(f"Cannot open video source {source}")
    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    fps = cap.get(cv2.CAP_PROP_FPS) if args.video else 0
    pacer = VideoPacer(fps)
    metrics = RunMetrics(args.metrics_file, args.metrics_history,
                         "video" if args.video else "camera",
                         "target" if args.target else "people",
                         args.experiment, args.condition, Path(args.model).name)
    detector.metrics = metrics
    every_frame = args.video is not None and args.every_frame
    frames = None if every_frame else LatestFrames()
    worker = None
    if frames is not None:
        worker = threading.Thread(target=frames.run, args=(detector, metrics), daemon=True)
        worker.start()
    last_preview = 0.0
    last_metrics_write = time.monotonic()
    cpu_process = psutil.Process()
    cpu_process.cpu_percent(None)
    stop_requested = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.set())

    try:
        while (frames is None or not frames.stopped) and not stop_requested.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            if frames is None:
                inference_started = time.perf_counter()
                result = detector.process(frame)
                metrics.record_inference(time.perf_counter() - inference_started)
            else:
                frames.submit(frame)
                with frames.condition:
                    result = frames.result
            now = time.monotonic()
            metrics.record_capture(frame.nbytes)
            if now - last_metrics_write >= 1:
                cpu_percent = cpu_process.cpu_percent(None) / max(psutil.cpu_count() or 1, 1)
                metrics.record_cpu(cpu_percent)
                metrics.write()
                last_metrics_write = now
            if args.preview_file and now - last_preview < 1 / 15:
                if args.video:
                    pacer.wait()
                continue
            preview = draw_preview(frame, result)
            if args.preview_file:
                ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    temporary = args.preview_file.with_suffix(".tmp")
                    try:
                        temporary.write_bytes(encoded.tobytes())
                        os.replace(temporary, args.preview_file)
                    except OSError:
                        pass
                last_preview = now
            else:
                cv2.imshow("Edge AI demo", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.video:
                pacer.wait()
        if frames is not None and frames.error:
            raise RuntimeError("Detection worker failed") from frames.error
    finally:
        if frames is not None:
            frames.stop()
        cap.release()
        if worker is not None:
            worker.join(timeout=3)
        cv2.destroyAllWindows()
        metrics.finalize()


if __name__ == "__main__":
    main()
