import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from botocore.exceptions import ClientError

from edge.edge_computing import Detector, TargetVotes, VideoPacer, isolated_crop
from edge.event_store import EventStore, delete_cloud_object
from edge.evaluate import evaluate_video, read_annotations, write_report
from edge.metrics import RunMetrics
from edge import edge_computing, local_dashboard


class DemoLogicTests(unittest.TestCase):
    def test_votes_require_independent_checks_and_reset_on_region_change(self):
        votes = TargetVotes()
        box = (0, 0, 20, 20)
        self.assertFalse(votes.update(box, True))
        self.assertFalse(votes.update(box, True))
        self.assertTrue(votes.update(box, True))
        self.assertFalse(votes.update(box, False))
        self.assertFalse(votes.update((50, 50, 70, 70), True))
        self.assertFalse(votes.update(None, False))

    def test_video_pacer_throttles_frames_to_source_rate(self):
        with patch("edge.edge_computing.time.monotonic", return_value=10), \
                patch("edge.edge_computing.time.sleep") as sleep:
            pacer = VideoPacer(20)
            pacer.wait()
        sleep.assert_called_once()
        self.assertAlmostEqual(sleep.call_args.args[0], 0.05)

    def test_crop_masks_other_person(self):
        frame = np.ones((20, 20, 3), dtype=np.uint8) * 255
        crop = isolated_crop(frame, (0, 0, 15, 15),
                             [(0, 0, 15, 15), (10, 10, 20, 20)])
        self.assertTrue(np.all(crop[10:15, 10:15] == 0))
        self.assertTrue(np.all(crop[:5, :5] == 255))

    def test_people_only_mode_reports_detected_people(self):
        detection = SimpleNamespace(
            cls=SimpleNamespace(item=lambda: 0),
            conf=SimpleNamespace(item=lambda: 0.9),
            xyxy=[SimpleNamespace(tolist=lambda: [10, 10, 50, 90])],
        )
        detector = Detector.__new__(Detector)
        detector.model = lambda *args, **kwargs: [SimpleNamespace(boxes=[detection])]
        detector.model.names = {0: "person"}
        detector.matcher = None
        detector.args = SimpleNamespace(
            no_events=True, face_interval=3, confidence=0.25, image_size=1280)
        detector.votes = TargetVotes()
        detector.counts = {}
        detector.last_saved = {}
        detector.last_cloud = float("-inf")
        detector.frame_number = 0
        detector.confirmed_box = None
        with patch("edge.edge_computing.time.monotonic", return_value=1):
            persons, _, _, status = detector.process(np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertEqual(len(persons), 1)
        self.assertEqual(status, "Detected 1 person")

    def test_drone_vehicle_detection_creates_event_after_three_frames(self):
        detection = SimpleNamespace(
            cls=SimpleNamespace(item=lambda: 2),
            conf=SimpleNamespace(item=lambda: 0.9),
            xyxy=[SimpleNamespace(tolist=lambda: [10, 10, 50, 90])],
        )
        detector = Detector.__new__(Detector)
        detector.model = lambda *args, **kwargs: [SimpleNamespace(boxes=[detection])]
        detector.model.names = {2: "car"}
        detector.matcher = None
        detector.args = SimpleNamespace(
            no_events=False, face_interval=3, confidence=0.25, image_size=1280)
        detector.votes = TargetVotes()
        detector.counts = {}
        detector.last_saved = {}
        detector.last_cloud = float("-inf")
        detector.frame_number = 0
        detector.confirmed_box = None
        detector.store = Mock()
        with patch("edge.edge_computing.time.monotonic", return_value=1):
            for _ in range(3):
                _, events, _, _ = detector.process(np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertEqual(events[0][0], "car")
        detector.store.save.assert_called_once()
        label, confidence, crop = detector.store.save.call_args.args
        self.assertEqual((label, confidence), ("car", 0.9))
        self.assertTrue(np.array_equal(crop, np.zeros((80, 40, 3), dtype=np.uint8)))

    def test_people_and_supported_bag_classes_are_logged(self):
        names = {0: "person", 1: "cell phone", 2: "backpack", 3: "pen"}

        def detection(class_id, confidence):
            return SimpleNamespace(
                cls=SimpleNamespace(item=lambda: class_id),
                conf=SimpleNamespace(item=lambda: confidence),
                xyxy=[SimpleNamespace(tolist=lambda: [10, 10, 50, 50])],
            )

        model = Mock(return_value=[SimpleNamespace(boxes=[
            detection(0, 0.9), detection(1, 0.8), detection(2, 0.7), detection(3, 0.6),
        ])])
        model.names = names
        detector = Detector.__new__(Detector)
        detector.model = model
        detector.matcher = object()
        detector.args = SimpleNamespace(
            no_events=False, face_interval=100, confidence=0.25, image_size=1280,
            classes=["person", "cell phone", "pen", "bag", "laptop", "car"])
        detector.votes = TargetVotes()
        detector.counts = {}
        detector.last_saved = {}
        detector.last_cloud = float("-inf")
        detector.frame_number = 0
        detector.confirmed_box = None
        detector.status = "Waiting for target"
        detector.store = Mock()

        with patch("edge.edge_computing.time.monotonic", return_value=1):
            for _ in range(3):
                detector.process(np.zeros((60, 60, 3), dtype=np.uint8))

        logged_labels = {call.args[0] for call in detector.store.save.call_args_list}
        self.assertEqual(logged_labels, {"person", "cell phone", "backpack", "pen"})
        self.assertEqual(model.call_args.kwargs["conf"], 0.25)
        self.assertEqual(model.call_args.kwargs["imgsz"], 1280)

    def test_world_detector_uses_configured_text_classes(self):
        model = Mock()
        args = SimpleNamespace(
            model="yolov8s-world.pt", classes=["person", "pen", "bag"],
            target=None, threshold=0.7)
        with patch("ultralytics.YOLOWorld", return_value=model) as load_world, \
                patch("edge.edge_computing.EventStore"):
            Detector(args)
        load_world.assert_called_once_with("yolov8s-world.pt")
        model.set_classes.assert_called_once_with(args.classes)

    def test_every_frame_video_mode_processes_each_frame(self):
        captured = [np.zeros((20, 20, 3), dtype=np.uint8) for _ in range(2)]
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 25
        capture.read.side_effect = [(True, frame) for frame in captured] + [(False, None)]
        detector = Mock()
        detector.process.return_value = ([], [], None, "test")
        metrics = Mock()
        cpu_process = Mock()
        argv = ["edge_computing", "--video", "clip.mp4", "--every-frame"]

        with patch.object(sys, "argv", argv), \
                patch.object(edge_computing, "Detector", return_value=detector), \
                patch.object(edge_computing.cv2, "VideoCapture", return_value=capture), \
                patch.object(edge_computing, "RunMetrics", return_value=metrics), \
                patch.object(edge_computing, "VideoPacer") as pacer, \
                patch.object(edge_computing.psutil, "Process", return_value=cpu_process), \
                patch.object(edge_computing.signal, "signal"), \
                patch.object(edge_computing, "draw_preview", side_effect=lambda frame, _: frame), \
                patch.object(edge_computing.cv2, "imshow"), \
                patch.object(edge_computing.cv2, "waitKey", return_value=0), \
                patch.object(edge_computing.cv2, "destroyAllWindows"):
            edge_computing.main()

        self.assertEqual(detector.process.call_count, len(captured))
        self.assertEqual(metrics.record_inference.call_count, len(captured))
        pacer.return_value.wait.assert_called()

    def test_event_and_cloud_files(self):
        with tempfile.TemporaryDirectory() as temp:
            events, cloud = Path(temp) / "events", Path(temp) / "cloud"
            store = EventStore(events, cloud)
            image = np.zeros((10, 10, 3), dtype=np.uint8)
            local = store.save("laptop", 0.8, image)
            target = store.save("target", 0.9, image, cloud=True)
            self.assertFalse((cloud / local["image"]).exists())
            self.assertTrue((cloud / target["image"]).exists())
            self.assertGreater(target["cloud_bytes"], 0)
            self.assertEqual(target["cloud_backend"], "simulated")
            self.assertGreater(target["event_bytes"], 0)
            self.assertEqual(json.loads((events / (target["id"] + ".json")).read_text())["label"], "target")
            with patch.object(local_dashboard, "EVENTS", events):
                self.assertEqual(len(local_dashboard.recent_events()), 2)
                self.assertEqual(len(local_dashboard.recent_events(label="target")), 1)
                self.assertEqual(len(local_dashboard.recent_events(
                    start_date=target["timestamp"][:10],
                    end_date=target["timestamp"][:10])), 2)

    def test_event_store_uploads_target_snapshot_to_s3(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            client = Mock()
            client.put_object.return_value = {"VersionId": "s3-version"}
            store = EventStore(root / "events", root / "cloud", "test-bucket",
                               "target-events", s3_client=client)
            image = np.zeros((10, 10, 3), dtype=np.uint8)

            event = store.save("target", 0.9, image, cloud=True)

            request = client.put_object.call_args.kwargs
            self.assertEqual(request["Bucket"], "test-bucket")
            self.assertEqual(request["Key"], "target-events/" + event["image"])
            self.assertEqual(request["ContentType"], "image/jpeg")
            self.assertEqual(len(request["Body"]), event["cloud_bytes"])
            self.assertEqual(event["cloud_backend"], "s3")
            self.assertEqual(event["cloud_version_id"], "s3-version")
            self.assertFalse((root / "cloud" / event["image"]).exists())
            self.assertEqual(
                json.loads((root / "events" / (event["id"] + ".json")).read_text())["cloud_key"],
                request["Key"],
            )

    def test_event_store_surfaces_s3_upload_failure_without_local_orphan(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            client = Mock()
            client.put_object.side_effect = ClientError(
                {"Error": {"Code": "AccessDenied", "Message": "denied"}}, "PutObject")
            store = EventStore(root / "events", root / "cloud", "test-bucket",
                               s3_client=client)

            with self.assertRaisesRegex(OSError, "Could not upload target snapshot"):
                store.save("target", 0.9, np.zeros((10, 10, 3), dtype=np.uint8), cloud=True)

            self.assertEqual(list((root / "events").glob("*.jpg")), [])
            self.assertEqual(list((root / "events").glob("*.json")), [])

    def test_s3_retention_deletes_exact_uploaded_version(self):
        client = Mock()
        delete_cloud_object({
            "cloud_backend": "s3",
            "cloud_bucket": "test-bucket",
            "cloud_key": "target-events/snapshot.jpg",
            "cloud_version_id": "version-1",
        }, s3_client=client)
        client.delete_object.assert_called_once_with(
            Bucket="test-bucket",
            Key="target-events/snapshot.jpg",
            VersionId="version-1",
        )

    def test_run_metrics_and_experiment_history(self):
        with tempfile.TemporaryDirectory() as temp:
            current, history = Path(temp) / "current.json", Path(temp) / "history.jsonl"
            metrics = RunMetrics(current, history, "video", "people", "test", "daylight",
                                 "yolov8n.pt")
            metrics.record_capture(1000)
            metrics.record_capture(500)
            metrics.record_inference(0.01)
            metrics.record_cpu(25)
            metrics.record_cloud_bytes(200)
            metrics.record_cloud_bytes(50, "s3")
            snapshot = metrics.snapshot()
            self.assertEqual(snapshot["estimated_bytes_saved"], 1250)
            self.assertEqual(snapshot["simulated_cloud_bytes"], 200)
            self.assertEqual(snapshot["s3_payload_bytes"], 50)
            self.assertEqual(snapshot["network_bytes_transferred"], 50)
            self.assertEqual(snapshot["model"], "yolov8n.pt")
            metrics.finalize()
            metrics.finalize()
            self.assertTrue(current.is_file())
            self.assertEqual(len(history.read_text().splitlines()), 1)

    def test_evaluation_report_uses_frame_presence_and_box_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            annotations_path = root / "labels.csv"
            annotations_path.write_text(
                "frame,label,x1,y1,x2,y2\n0,person,10,10,30,40\n", encoding="utf-8")
            annotations = read_annotations(annotations_path)
            detection = SimpleNamespace(
                cls=SimpleNamespace(item=lambda: 0),
                xyxy=[SimpleNamespace(tolist=lambda: [10, 10, 30, 40])],
            )

            class Capture:
                def __init__(self):
                    self.frames = iter([np.zeros((50, 50, 3)), np.zeros((50, 50, 3))])

                def isOpened(self):
                    return True

                def read(self):
                    try:
                        return True, next(self.frames)
                    except StopIteration:
                        return False, None

                def release(self):
                    pass

            class Model:
                names = {0: "person"}

                def __call__(self, image, **kwargs):
                    boxes = [detection] if image[0, 0, 0] == 0 and not self.called else []
                    self.called = True
                    return [SimpleNamespace(boxes=boxes)]

                called = False

            with patch("edge.evaluate.cv2.VideoCapture", return_value=Capture()):
                report = evaluate_video(root / "test.mp4", annotations, Model())
            self.assertEqual(report["overall_object_detection"]["precision"], 1)
            self.assertEqual(report["overall_object_detection"]["recall"], 1)
            self.assertEqual(report["overall_frame_presence"]["accuracy"], 1)
            markdown, json_path = write_report(report, root / "report.md")
            self.assertTrue(markdown.is_file())
            self.assertTrue(json_path.is_file())


if __name__ == "__main__":
    unittest.main()
