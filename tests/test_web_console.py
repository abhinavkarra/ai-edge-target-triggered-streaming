import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from edge import web_app


class ConsoleTests(unittest.TestCase):
    def test_worker_options_and_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.jpg"
            target.touch()
            process = Mock()
            process.poll.return_value = None
            with patch.multiple(web_app, RUNTIME=root, PREVIEW=root / "preview.jpg",
                                LOG=root / "worker.log", DEFAULT_TARGET=target,
                                PROCESS=None, RUN_CONFIG=None,
                                LAST_ERROR=""), patch.object(web_app.subprocess, "Popen", return_value=process) as launch:
                web_app.start_worker({"target": "default", "camera": 1, "electronics": False})
                args = launch.call_args.args[0]
                self.assertIn("--no-events", args)
                self.assertIn("--preview-file", args)
                self.assertTrue(web_app.worker_state()["running"])
                self.assertFalse(web_app.worker_state()["config"]["s3_upload"])
                web_app.stop_worker()
                process.terminate.assert_called_once()
                self.assertFalse(web_app.worker_state()["running"])

    def test_video_source_starts_from_uploaded_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_id = "b" * 32
            video = root / (video_id + ".mp4")
            video.touch()
            process = Mock()
            process.poll.return_value = None
            with patch.multiple(web_app, RUNTIME=root, VIDEO_UPLOADS=root,
                                PREVIEW=root / "preview.jpg", LOG=root / "worker.log",
                                PROCESS=None, RUN_CONFIG=None, LAST_ERROR=""), \
                    patch.object(web_app.subprocess, "Popen", return_value=process) as launch:
                web_app.start_worker({"mode": "people", "source": "video",
                                      "video_id": video_id, "events": True,
                                      "model": "yolov8n.pt"})
                args = launch.call_args.args[0]
                self.assertIn("--video", args)
                self.assertIn(str(video), args)
                self.assertIn("--every-frame", args)
                self.assertIn("0.25", args)
                self.assertIn("1280", args)
                self.assertNotIn("--camera", args)
                self.assertIn(str(web_app.ROOT / "yolov8n.pt"), args)
                self.assertEqual(web_app.worker_state()["config"]["model"], "yolov8n.pt")
                self.assertTrue(web_app.worker_state()["config"]["every_frame"])
                web_app.stop_worker()

    def test_s3_upload_requires_opt_in_and_passes_server_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.jpg"
            target.touch()
            process = Mock()
            process.poll.return_value = None
            with patch.multiple(web_app, RUNTIME=root, PREVIEW=root / "preview.jpg",
                                LOG=root / "worker.log", DEFAULT_TARGET=target,
                                PROCESS=None, RUN_CONFIG=None, LAST_ERROR=""), \
                    patch.dict(web_app.os.environ, {
                        "EDGE_S3_BUCKET": "example-bucket",
                        "EDGE_S3_PREFIX": "tests/",
                    }), \
                    patch.object(web_app.subprocess, "Popen", return_value=process) as launch:
                web_app.start_worker({
                    "mode": "target", "target": "default", "s3_upload": True,
                })
                args = launch.call_args.args[0]
                self.assertEqual(args[args.index("--s3-bucket") + 1], "example-bucket")
                self.assertEqual(args[args.index("--s3-prefix") + 1], "tests")
                self.assertTrue(web_app.worker_state()["config"]["s3_upload"])
                web_app.stop_worker()

    def test_video_upload_is_stored_and_listed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"sample video"
            handler = web_app.Handler.__new__(web_app.Handler)
            handler.headers = {"Content-Length": str(len(payload))}
            handler.rfile = io.BytesIO(payload)
            handler.send_json = Mock()
            capture = Mock()
            capture.read.return_value = (True, np.zeros((2, 2, 3), dtype=np.uint8))
            with patch.multiple(web_app, VIDEO_UPLOADS=root), \
                    patch.object(web_app, "worker_state", return_value={"running": False}), \
                    patch.object(web_app.cv2, "VideoCapture", return_value=capture):
                handler.receive_video("sample.mp4")
                response, status = handler.send_json.call_args.args
                self.assertEqual(status, 201)
                stored = web_app.video_path(response["id"])
                self.assertIsNotNone(stored)
                self.assertEqual(stored.read_bytes(), payload)
                self.assertEqual(web_app.video_list(), [response])

    def test_retention_endpoint_deletes_uploaded_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_id = "c" * 32
            video = root / (video_id + ".mp4")
            metadata = root / (video_id + ".json")
            video.touch()
            metadata.write_text(json.dumps({"name": "clip"}), encoding="utf-8")
            handler = web_app.Handler.__new__(web_app.Handler)
            handler.headers = {}
            handler.path = "/api/videos/" + video_id
            handler.send_json = Mock()
            with patch.multiple(web_app, VIDEO_UPLOADS=root), \
                    patch.object(web_app, "worker_state", return_value={"running": False}):
                handler.do_DELETE()
            self.assertFalse(video.exists())
            self.assertFalse(metadata.exists())
            self.assertEqual(handler.send_json.call_args.args[0], {"deleted": 1})

    def test_retention_deletes_reference_and_event_copies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identifier = "d" * 32
            uploads, events, cloud = root / "uploads", root / "events", root / "cloud"
            for path in (uploads / (identifier + ".jpg"),
                         uploads / (identifier + ".json"),
                         events / (identifier + ".jpg"),
                         events / (identifier + ".json"),
                         cloud / (identifier + ".jpg")):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            for route in ("/api/targets/" + identifier, "/api/events/" + identifier):
                handler = web_app.Handler.__new__(web_app.Handler)
                handler.headers = {}
                handler.path = route
                handler.send_json = Mock()
                with patch.multiple(web_app, UPLOADS=uploads, EVENTS=events, ROOT=root), \
                        patch.object(web_app, "worker_state", return_value={"running": False}):
                    handler.do_DELETE()
                self.assertEqual(handler.send_json.call_args.args[0], {"deleted": 1})
            self.assertFalse((uploads / (identifier + ".jpg")).exists())
            self.assertFalse((events / (identifier + ".jpg")).exists())
            self.assertFalse((cloud / (identifier + ".jpg")).exists())

    def test_s3_retention_deletes_the_recorded_version_before_local_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identifier = "e" * 32
            events = root / "events"
            events.mkdir()
            image = events / (identifier + ".jpg")
            metadata = events / (identifier + ".json")
            image.write_bytes(b"snapshot")
            metadata.write_text(json.dumps({
                "cloud_backend": "s3",
                "cloud_bucket": "example-bucket",
                "cloud_key": "target-events/" + identifier + ".jpg",
                "cloud_version_id": "version-1",
            }), encoding="utf-8")
            handler = web_app.Handler.__new__(web_app.Handler)
            handler.headers = {}
            handler.path = "/api/events/" + identifier
            handler.send_json = Mock()
            with patch.multiple(web_app, EVENTS=events, ROOT=root), \
                    patch.object(web_app, "worker_state", return_value={"running": False}), \
                    patch.object(web_app, "delete_cloud_object") as delete_cloud:
                handler.do_DELETE()
            delete_cloud.assert_called_once()
            self.assertFalse(image.exists())
            self.assertFalse(metadata.exists())
            self.assertEqual(handler.send_json.call_args.args[0], {"deleted": 1})

    def test_s3_retention_failure_preserves_local_event_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identifier = "f" * 32
            events = root / "events"
            events.mkdir()
            image = events / (identifier + ".jpg")
            metadata = events / (identifier + ".json")
            image.write_bytes(b"snapshot")
            metadata.write_text(json.dumps({
                "cloud_backend": "s3",
                "cloud_bucket": "example-bucket",
                "cloud_key": "target-events/" + identifier + ".jpg",
            }), encoding="utf-8")
            handler = web_app.Handler.__new__(web_app.Handler)
            handler.headers = {}
            handler.path = "/api/events/" + identifier
            handler.send_json = Mock()
            with patch.multiple(web_app, EVENTS=events, ROOT=root), \
                    patch.object(web_app, "worker_state", return_value={"running": False}), \
                    patch.object(web_app, "delete_cloud_object", side_effect=OSError("S3 unavailable")):
                handler.do_DELETE()
            self.assertTrue(image.exists())
            self.assertTrue(metadata.exists())
            self.assertEqual(handler.send_json.call_args.args[1], 500)

    def test_people_mode_starts_without_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process = Mock()
            process.poll.return_value = None
            with patch.multiple(web_app, RUNTIME=root, PREVIEW=root / "preview.jpg",
                                LOG=root / "worker.log", PROCESS=None, RUN_CONFIG=None,
                                LAST_ERROR=""), patch.object(web_app.subprocess, "Popen", return_value=process) as launch:
                web_app.start_worker({"mode": "people", "camera": 0, "electronics": True})
                args = launch.call_args.args[0]
                self.assertNotIn("--target", args)
                self.assertEqual(web_app.worker_state()["config"]["mode"], "people")
                web_app.stop_worker()

    def test_world_model_passes_custom_classes_to_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process = Mock()
            process.poll.return_value = None
            with patch.multiple(web_app, RUNTIME=root, PREVIEW=root / "preview.jpg",
                                LOG=root / "worker.log", PROCESS=None, RUN_CONFIG=None,
                                LAST_ERROR=""), patch.object(web_app.subprocess, "Popen", return_value=process) as launch:
                web_app.start_worker({
                    "mode": "people", "camera": 0, "model": "yolov8s-world.pt",
                    "classes": "person, pen, bag",
                })
                args = launch.call_args.args[0]
                self.assertEqual(args[args.index("--classes") + 1], "person,pen,bag")
                self.assertEqual(
                    web_app.worker_state()["config"]["classes"], ["person", "pen", "bag"])
                web_app.stop_worker()

    def test_reject_invalid_settings(self):
        with self.assertRaises(ValueError):
            web_app.start_worker({"target": "../unknown", "camera": 0})
        with self.assertRaises(ValueError):
            web_app.start_worker({"target": "default", "camera": -1})
        with self.assertRaises(ValueError):
            web_app.start_worker({"target": "default", "electronics": "false"})
        with self.assertRaises(ValueError):
            web_app.start_worker({"mode": "people", "model": "../custom.pt"})
        with self.assertRaises(ValueError):
            web_app.start_worker({"mode": "people", "every_frame": "yes"})
        with self.assertRaises(ValueError):
            web_app.start_worker({"mode": "people", "classes": "person, pen, pen"})
        with self.assertRaises(ValueError):
            web_app.start_worker({"mode": "people", "s3_upload": True})
        with patch.dict(web_app.os.environ, {"EDGE_S3_BUCKET": ""}), \
                patch.object(web_app, "target_path", return_value=Path("reference.jpg")):
            with self.assertRaisesRegex(ValueError, "EDGE_S3_BUCKET"):
                web_app.start_worker({
                    "mode": "target", "target": "default", "s3_upload": True,
                })

    def test_reference_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identifier = "a" * 32
            cv2.imwrite(str(root / (identifier + ".jpg")), np.zeros((32, 32, 3), dtype=np.uint8))
            (root / (identifier + ".json")).write_text(json.dumps({"name": "Photo"}))
            with patch.object(web_app, "UPLOADS", root):
                self.assertEqual(web_app.target_path(identifier), root / (identifier + ".jpg"))
                self.assertIn({"id": identifier, "name": "Photo"}, web_app.target_list())
                self.assertIsNone(web_app.target_path("../photo"))


if __name__ == "__main__":
    unittest.main()
