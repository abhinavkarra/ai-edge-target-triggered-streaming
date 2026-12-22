"""Per-run performance and bandwidth metrics."""

import json
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


class RunMetrics:
    def __init__(self, current_path, history_path, source, mode, experiment, condition,
                 model="yolov8s.pt"):
        self.current_path = Path(current_path)
        self.history_path = Path(history_path)
        self.run_id = uuid.uuid4().hex
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started = time.monotonic()
        self.source = source
        self.mode = mode
        self.experiment = experiment
        self.condition = condition
        self.model = model
        self.captured_frames = 0
        self.captured_bytes = 0
        self.inference_count = 0
        self.inference_seconds = 0.0
        self.inference_samples = []
        self.cpu_total = 0.0
        self.cpu_samples = 0
        self.simulated_cloud_bytes = 0
        self.s3_payload_bytes = 0
        self._lock = threading.Lock()
        self._finalized = False

    def record_capture(self, byte_count):
        with self._lock:
            self.captured_frames += 1
            self.captured_bytes += byte_count

    def record_inference(self, seconds):
        with self._lock:
            self.inference_count += 1
            self.inference_seconds += seconds
            self.inference_samples.append(seconds)
            if len(self.inference_samples) > 3000:
                del self.inference_samples[:1000]

    def record_cpu(self, percent):
        with self._lock:
            self.cpu_total += percent
            self.cpu_samples += 1

    def record_cloud_bytes(self, byte_count, backend="simulated"):
        with self._lock:
            if backend == "simulated":
                self.simulated_cloud_bytes += byte_count
            elif backend == "s3":
                self.s3_payload_bytes += byte_count
            else:
                raise ValueError(f"Unknown cloud backend: {backend}")

    def snapshot(self):
        with self._lock:
            duration = max(time.monotonic() - self.started, 0.001)
            samples = sorted(self.inference_samples)
            percentile = samples[max(0, math.ceil(len(samples) * 0.95) - 1)] if samples else 0
            cloud_bytes = self.simulated_cloud_bytes + self.s3_payload_bytes
            saved = max(0, self.captured_bytes - cloud_bytes)
            return {
                "run_id": self.run_id,
                "started_at": self.started_at,
                "duration_seconds": round(duration, 3),
                "source": self.source,
                "mode": self.mode,
                "experiment": self.experiment,
                "condition": self.condition,
                "model": self.model,
                "captured_frames": self.captured_frames,
                "processed_frames": self.inference_count,
                "capture_fps": round(self.captured_frames / duration, 2),
                "inference_fps": round(self.inference_count / duration, 2),
                "mean_inference_ms": round(self.inference_seconds * 1000 / self.inference_count, 2)
                if self.inference_count else 0,
                "p95_inference_ms": round(percentile * 1000, 2),
                "mean_cpu_percent": round(self.cpu_total / self.cpu_samples, 2)
                if self.cpu_samples else 0,
                "raw_frame_bytes": self.captured_bytes,
                "simulated_cloud_bytes": self.simulated_cloud_bytes,
                "s3_payload_bytes": self.s3_payload_bytes,
                "estimated_bytes_saved": saved,
                "estimated_savings_percent": round(saved * 100 / self.captured_bytes, 2)
                if self.captured_bytes else 0,
                "network_bytes_transferred": self.s3_payload_bytes,
                "bandwidth_note": "Savings compare raw local frames with simulated JPEG bytes or S3 JPEG payload bytes. S3 counts exclude HTTP/TLS overhead; localhost preview traffic is excluded.",
            }

    def write(self):
        data = self.snapshot()
        self.current_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.current_path.with_suffix(self.current_path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(self.current_path)
        return data

    def finalize(self):
        with self._lock:
            if self._finalized:
                return
            self._finalized = True
        data = self.write()
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as history:
            history.write(json.dumps(data) + "\n")
