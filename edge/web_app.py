"""Local web console for the edge demo. Run with python -m edge.web_app."""

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from edge.event_store import delete_cloud_object
from edge.local_dashboard import EVENTS, recent_events

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
RUNTIME = Path(os.environ.get("EDGE_RUNTIME_DIR", str(ROOT / "instance" / "web"))).resolve()
UPLOADS = RUNTIME / "targets"
VIDEO_UPLOADS = RUNTIME / "videos"
PREVIEW = RUNTIME / "preview.jpg"
METRICS = RUNTIME / "metrics.json"
METRICS_HISTORY = RUNTIME / "metrics-history.jsonl"
DEFAULT_TARGET = ROOT / "targets" / "target.jpg"
MAX_UPLOAD = 8 * 1024 * 1024
MAX_VIDEO_UPLOAD = 512 * 1024 * 1024
VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4", ".webm"}
LOCK = threading.Lock()
PROCESS = None
RUN_CONFIG = None
LAST_ERROR = ""
LOG = RUNTIME / "worker.log"


def target_list():
    targets = []
    if DEFAULT_TARGET.is_file():
        targets.append({"id": "default", "name": "Default reference"})
    for path in UPLOADS.glob("*.json"):
        if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
            continue
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            if (UPLOADS / (path.stem + ".jpg")).is_file():
                targets.append({"id": path.stem, "name": item["name"]})
        except (OSError, ValueError, KeyError):
            continue
    return targets


def target_path(target_id):
    if target_id == "default":
        return DEFAULT_TARGET if DEFAULT_TARGET.is_file() else None
    if isinstance(target_id, str) and re.fullmatch(r"[0-9a-f]{32}", target_id):
        path = UPLOADS / (target_id + ".jpg")
        return path if path.is_file() else None
    return None


def video_path(video_id):
    if not isinstance(video_id, str) or not re.fullmatch(r"[0-9a-f]{32}", video_id):
        return None
    for suffix in VIDEO_SUFFIXES:
        path = VIDEO_UPLOADS / (video_id + suffix)
        if path.is_file():
            return path
    return None


def video_list():
    videos = []
    for path in VIDEO_UPLOADS.glob("*.json"):
        if not re.fullmatch(r"[0-9a-f]{32}", path.stem) or video_path(path.stem) is None:
            continue
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            videos.append({"id": path.stem, "name": item["name"]})
        except (OSError, ValueError, KeyError):
            continue
    return sorted(videos, key=lambda item: item["name"].lower())


def metrics_history():
    if not METRICS_HISTORY.is_file():
        return []
    records = []
    for line in METRICS_HISTORY.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records[-100:]


def worker_state():
    global PROCESS, LAST_ERROR
    with LOCK:
        if PROCESS is not None and PROCESS.poll() is not None:
            code = PROCESS.returncode
            PROCESS = None
            if code:
                try:
                    LAST_ERROR = LOG.read_text(encoding="utf-8", errors="replace")[-1800:]
                except OSError:
                    LAST_ERROR = f"Worker exited with code {code}"
        running = PROCESS is not None
        return {
            "running": running,
            "preview": running and PREVIEW.is_file(),
            "config": RUN_CONFIG if running else None,
            "error": LAST_ERROR,
        }


def start_worker(config):
    global PROCESS, RUN_CONFIG, LAST_ERROR
    mode = config.get("mode", "target")
    if not isinstance(mode, str) or mode not in {"people", "target"}:
        raise ValueError("Select a valid detection mode.")
    target = target_path(config.get("target")) if mode == "target" else None
    if mode == "target" and target is None:
        raise ValueError("Select an available reference photo.")
    source = config.get("source", "camera")
    if not isinstance(source, str) or source not in {"camera", "video"}:
        raise ValueError("Select a valid video source.")
    s3_upload = config.get("s3_upload", False)
    if type(s3_upload) is not bool:
        raise ValueError("Select a valid AWS S3 upload setting.")
    s3_bucket = None
    s3_prefix = ""
    if s3_upload:
        if mode != "target":
            raise ValueError("AWS S3 uploads are available only in target-matching mode.")
        s3_bucket = os.environ.get("EDGE_S3_BUCKET", "").strip()
        if not s3_bucket:
            raise ValueError("Set EDGE_S3_BUCKET before enabling AWS S3 uploads.")
        s3_prefix = os.environ.get("EDGE_S3_PREFIX", "target-events/").strip().strip("/")
        if len(s3_prefix.encode("utf-8")) > 900:
            raise ValueError("EDGE_S3_PREFIX must be 900 bytes or fewer.")
    video = video_path(config.get("video_id")) if source == "video" else None
    if source == "video" and video is None:
        raise ValueError("Upload or select a valid video clip.")
    every_frame = config.get("every_frame", source == "video")
    camera = config.get("camera", 0)
    events = config.get("events", config.get("electronics", True))
    model = config.get("model", "yolov8s.pt")
    classes = config.get("classes", "person, phone, pen, bag, laptop, car")
    if not isinstance(classes, str):
        raise ValueError("Enter detection classes as comma-separated labels.")
    classes = [label.strip().lower() for label in classes.split(",")]
    experiment = config.get("experiment", "demo")
    condition = config.get("condition", "default")
    if ((source == "camera" and (type(camera) is not int or not 0 <= camera <= 9))
            or type(events) is not bool or type(every_frame) is not bool
            or not isinstance(model, str)
            or model not in {"yolov8n.pt", "yolov8s.pt", "yolov8s-world.pt"}
            or not classes or len(classes) > 20
            or any(not label or len(label) > 64 for label in classes)
            or len(set(classes)) != len(classes)
            or not isinstance(experiment, str) or not experiment.strip() or len(experiment) > 80
            or not isinstance(condition, str) or not condition.strip() or len(condition) > 80):
        raise ValueError("Invalid camera, model, event, or experiment setting.")
    with LOCK:
        if PROCESS is not None and PROCESS.poll() is None:
            raise ValueError("The detector is already running.")
        RUNTIME.mkdir(parents=True, exist_ok=True)
        PREVIEW.unlink(missing_ok=True)
        METRICS.unlink(missing_ok=True)
        args = [sys.executable, "-u", "-m", "edge.edge_computing",
                "--preview-file", str(PREVIEW),
                "--metrics-file", str(METRICS),
                "--metrics-history", str(METRICS_HISTORY),
                "--model", str(ROOT / model),
                "--experiment", experiment.strip(),
                "--condition", condition.strip()]
        if model == "yolov8s-world.pt":
            args.extend(["--classes", ",".join(classes)])
        if video is not None:
            args.extend(["--video", str(video)])
            if every_frame:
                args.extend(["--every-frame", "--confidence", "0.25", "--image-size", "1280"])
        else:
            args.extend(["--camera", str(camera)])
        if target is not None:
            args.extend(["--target", str(target)])
        if s3_upload:
            args.extend(["--s3-bucket", s3_bucket, "--s3-prefix", s3_prefix])
        if not events:
            args.append("--no-events")
        with LOG.open("wb") as output:
            PROCESS = subprocess.Popen(
                args, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        RUN_CONFIG = {"mode": mode, "target": config.get("target"), "source": source,
                      "video_id": config.get("video_id"), "camera": camera, "events": events,
                      "every_frame": every_frame, "model": model, "classes": classes,
                      "experiment": experiment.strip(),
                      "condition": condition.strip(), "s3_upload": s3_upload}
        LAST_ERROR = ""


def stop_worker():
    global PROCESS, RUN_CONFIG, LAST_ERROR
    with LOCK:
        if PROCESS is not None and PROCESS.poll() is None:
            PROCESS.terminate()
            try:
                PROCESS.wait(timeout=5)
            except subprocess.TimeoutExpired:
                PROCESS.kill()
                PROCESS.wait()
        PROCESS = None
        RUN_CONFIG = None
        LAST_ERROR = ""
        PREVIEW.unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, value, status=200):
        self.send_data(json.dumps(value).encode("utf-8"), "application/json", status)

    def do_GET(self):
        path = urlsplit(self.path).path
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.css": ("app.css", "text/css; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8")}
        if path in static:
            name, mime = static[path]
            self.send_data((WEB / name).read_bytes(), mime)
        elif path == "/api/state":
            self.send_json(worker_state())
        elif path == "/api/targets":
            self.send_json(target_list())
        elif path == "/api/videos":
            self.send_json(video_list())
        elif path == "/api/metrics":
            if METRICS.is_file():
                self.send_json(json.loads(METRICS.read_text(encoding="utf-8")))
            else:
                self.send_json({})
        elif path == "/api/metrics/history":
            self.send_json(metrics_history())
        elif path == "/api/events":
            query = parse_qs(urlsplit(self.path).query)
            self.send_json(recent_events(
                label=query.get("label", [None])[0],
                start_date=query.get("start", [None])[0],
                end_date=query.get("end", [None])[0],
            ))
        elif path == "/api/preview":
            if worker_state()["preview"]:
                try:
                    self.send_data(PREVIEW.read_bytes(), "image/jpeg")
                    return
                except FileNotFoundError:
                    pass
            self.send_error(404)
        elif re.fullmatch(r"/api/target-image/(default|[0-9a-f]{32})", path):
            image = target_path(path.rsplit("/", 1)[1])
            if image:
                self.send_data(image.read_bytes(), "image/jpeg")
            else:
                self.send_error(404)
        elif re.fullmatch(r"/api/event-image/[0-9a-f]{32}", path):
            image = EVENTS / (path.rsplit("/", 1)[1] + ".jpg")
            if image.is_file():
                self.send_data(image.read_bytes(), "image/jpeg")
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        # Browser requests must originate from this local console.
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.send_json({"error": "Origin not allowed."}, 403)
            return
        parsed = urlsplit(self.path)
        try:
            if parsed.path == "/api/videos":
                self.receive_video(parse_qs(parsed.query).get("name", [""])[0])
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_UPLOAD:
                raise ValueError("Upload exceeds the 8 MB limit.")
            data = self.rfile.read(length)
            if parsed.path == "/api/targets":
                if worker_state()["running"]:
                    raise ValueError("Stop the detector before uploading a reference.")
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
                if image is None or image.shape[0] * image.shape[1] > 20_000_000:
                    raise ValueError("Upload a valid image up to 20 megapixels.")
                name = parse_qs(parsed.query).get("name", ["Reference photo"])[0][:100]
                target_id = uuid.uuid4().hex
                UPLOADS.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(UPLOADS / (target_id + ".jpg")), image):
                    raise ValueError("Could not save the image.")
                (UPLOADS / (target_id + ".json")).write_text(
                    json.dumps({"name": name}), encoding="utf-8")
                self.send_json({"id": target_id, "name": name}, 201)
            elif parsed.path == "/api/start":
                config = json.loads(data or b"{}")
                if not isinstance(config, dict):
                    raise ValueError("Invalid settings.")
                start_worker(config)
                self.send_json({"ok": True})
            elif parsed.path == "/api/stop":
                stop_worker()
                self.send_json({"ok": True})
            else:
                self.send_error(404)
        except (ValueError, OSError, cv2.error) as error:
            self.send_json({"error": str(error)}, 400)

    def do_DELETE(self):
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.send_json({"error": "Origin not allowed."}, 403)
            return
        if worker_state()["running"]:
            self.send_json({"error": "Stop detection before deleting stored data."}, 409)
            return
        path = urlsplit(self.path).path
        try:
            if path == "/api/events":
                deleted = 0
                for record in EVENTS.glob("*.json"):
                    if re.fullmatch(r"[0-9a-f]{32}", record.stem):
                        self.delete_event_files(record.stem)
                        deleted += 1
                self.send_json({"deleted": deleted})
            elif re.fullmatch(r"/api/events/[0-9a-f]{32}", path):
                event_id = path.rsplit("/", 1)[1]
                if not (EVENTS / (event_id + ".json")).is_file():
                    self.send_json({"error": "Event not found."}, 404)
                    return
                self.delete_event_files(event_id)
                self.send_json({"deleted": 1})
            elif re.fullmatch(r"/api/targets/[0-9a-f]{32}", path):
                target_id = path.rsplit("/", 1)[1]
                image = UPLOADS / (target_id + ".jpg")
                metadata = UPLOADS / (target_id + ".json")
                if not image.is_file():
                    self.send_json({"error": "Uploaded reference not found."}, 404)
                    return
                image.unlink()
                metadata.unlink(missing_ok=True)
                self.send_json({"deleted": 1})
            elif re.fullmatch(r"/api/videos/[0-9a-f]{32}", path):
                video_id = path.rsplit("/", 1)[1]
                video = video_path(video_id)
                if video is None:
                    self.send_json({"error": "Uploaded video not found."}, 404)
                    return
                video.unlink()
                (VIDEO_UPLOADS / (video_id + ".json")).unlink(missing_ok=True)
                self.send_json({"deleted": 1})
            else:
                self.send_error(404)
        except (OSError, ValueError) as error:
            self.send_json({"error": str(error)}, 500)

    @staticmethod
    def delete_event_files(event_id):
        metadata = EVENTS / (event_id + ".json")
        if metadata.is_file():
            record = json.loads(metadata.read_text(encoding="utf-8"))
            delete_cloud_object(record)
        metadata.unlink(missing_ok=True)
        (EVENTS / (event_id + ".jpg")).unlink(missing_ok=True)
        (ROOT / "cloud" / (event_id + ".jpg")).unlink(missing_ok=True)

    def receive_video(self, original_name):
        if worker_state()["running"]:
            raise ValueError("Stop detection before uploading a video.")
        name = Path(original_name.replace("\\", "/")).name[:160]
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise ValueError("Upload an MP4, MOV, AVI, MKV, or WebM video.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("Invalid upload size.") from error
        if length <= 0 or length > MAX_VIDEO_UPLOAD:
            raise ValueError("Video must be between 1 byte and 512 MB.")
        target_id = uuid.uuid4().hex
        VIDEO_UPLOADS.mkdir(parents=True, exist_ok=True)
        destination = VIDEO_UPLOADS / (target_id + suffix)
        temporary = VIDEO_UPLOADS / f".{target_id}.upload{suffix}"
        remaining = length
        try:
            with temporary.open("wb") as output:
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("Video upload ended before all bytes arrived.")
                    output.write(chunk)
                    remaining -= len(chunk)
            capture = cv2.VideoCapture(str(temporary))
            try:
                valid, _ = capture.read()
            finally:
                capture.release()
            if not valid:
                raise ValueError("The uploaded file is not a readable video.")
            temporary.replace(destination)
            (VIDEO_UPLOADS / (target_id + ".json")).write_text(
                json.dumps({"name": name or "Drone video"}), encoding="utf-8")
        except (OSError, ValueError, cv2.error):
            temporary.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            raise
        self.send_json({"id": target_id, "name": name or "Drone video"}, 201)

    def log_message(self, format, *args):
        pass


def main():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 8766), Handler)
    print("Edge AI Console: http://127.0.0.1:8766")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_worker()
        server.server_close()


if __name__ == "__main__":
    main()
