"""Evaluate video detections against consented, frame-level CSV annotations."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2


LIMITATIONS = [
    "Results apply only to the supplied labeled video and conditions.",
    "Frame-level accuracy includes true-negative class/frame pairs and can be inflated by sparse classes.",
    "Detection quality depends on annotation consistency, camera altitude, resolution, lighting, and motion blur.",
    "Aerial-view performance depends on model training data and class-taxonomy alignment.",
]


def intersection_over_union(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_left = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    area_right = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    return intersection / max(area_left + area_right - intersection, 1)


def matched_count(ground_truth, predictions, threshold):
    pairs = sorted(
        ((intersection_over_union(left, right), i, j)
         for i, left in enumerate(ground_truth)
         for j, right in enumerate(predictions)),
        reverse=True,
    )
    used_ground_truth, used_predictions = set(), set()
    for score, ground_index, prediction_index in pairs:
        if score < threshold:
            break
        if ground_index not in used_ground_truth and prediction_index not in used_predictions:
            used_ground_truth.add(ground_index)
            used_predictions.add(prediction_index)
    return len(used_ground_truth)


def metric_values(counts, include_accuracy=True):
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    result = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall else 0,
        **dict(counts),
    }
    if include_accuracy:
        result["accuracy"] = round((tp + tn) / (tp + fp + fn + tn), 4) \
            if tp + fp + fn + tn else 0
    return result


def read_annotations(path):
    annotations = defaultdict(lambda: defaultdict(list))
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"frame", "label", "x1", "y1", "x2", "y2"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Annotation CSV needs frame,label,x1,y1,x2,y2 columns.")
        for line, row in enumerate(reader, start=2):
            try:
                frame = int(row["frame"])
                label = row["label"].strip()
                box = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid annotation at CSV line {line}.") from error
            if (frame < 0 or not label or not all(math.isfinite(value) for value in box)
                    or box[2] <= box[0] or box[3] <= box[1]):
                raise ValueError(f"Invalid annotation at CSV line {line}.")
            annotations[frame][label].append(box)
    if not annotations:
        raise ValueError("Annotation CSV contains no labeled objects.")
    return annotations


def evaluate_video(video_path, annotations, model, iou_threshold=0.5,
                   confidence_threshold=0.4, model_name="custom",
                   consent_confirmed=False):
    labels = sorted({label for frame in annotations.values() for label in frame})
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video: {video_path}")
    object_counts = {label: Counter() for label in labels}
    frame_counts = {label: Counter() for label in labels}
    frames = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            ground_truth = annotations.get(frames, {})
            result = model(image, conf=confidence_threshold, verbose=False)[0]
            predictions = defaultdict(list)
            for detection in result.boxes:
                label = model.names[int(detection.cls.item())]
                if label in frame_counts:
                    predictions[label].append(tuple(detection.xyxy[0].tolist()))
            for label in labels:
                expected = ground_truth.get(label, [])
                found = predictions.get(label, [])
                true_positives = matched_count(expected, found, iou_threshold)
                object_counts[label].update({
                    "tp": true_positives,
                    "fp": len(found) - true_positives,
                    "fn": len(expected) - true_positives,
                })
                if expected and found:
                    frame_counts[label]["tp"] += 1
                elif found:
                    frame_counts[label]["fp"] += 1
                elif expected:
                    frame_counts[label]["fn"] += 1
                else:
                    frame_counts[label]["tn"] += 1
            frames += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError("Video contains no readable frames.")
    if max(annotations) >= frames:
        raise ValueError("Annotations reference frame indexes beyond the video.")
    per_class = {}
    all_objects, all_frames = Counter(), Counter()
    for label in labels:
        per_class[label] = {
            "objects": metric_values(object_counts[label], include_accuracy=False),
            "frame_presence": metric_values(frame_counts[label]),
        }
        all_objects.update(object_counts[label])
        all_frames.update(frame_counts[label])
    return {
        "video": Path(video_path).name,
        "model": model_name,
        "frames_evaluated": frames,
        "classes": per_class,
        "overall_object_detection": metric_values(all_objects, include_accuracy=False),
        "overall_frame_presence": metric_values(all_frames),
        "limitations": LIMITATIONS,
        "consent_confirmed": consent_confirmed,
        "iou_threshold": iou_threshold,
        "confidence_threshold": confidence_threshold,
    }


def write_report(report, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    overall = report["overall_object_detection"]
    presence = report["overall_frame_presence"]
    rows = [
        "# Video detection evaluation",
        "",
        f"- Video: `{report['video']}`",
        f"- Model: `{report['model']}`",
        f"- Frames evaluated: {report['frames_evaluated']}",
        f"- IoU threshold: {report['iou_threshold']}",
        f"- Confidence threshold: {report['confidence_threshold']}",
        "- Consent: confirmed by evaluator" if report["consent_confirmed"]
        else "- Consent: not confirmed",
        "",
        "## Overall metrics",
        "",
        "| Metric | Object detection | Frame presence |",
        "|---|---:|---:|",
        f"| Accuracy | N/A | {presence['accuracy']:.4f} |",
        f"| Precision | {overall['precision']:.4f} | {presence['precision']:.4f} |",
        f"| Recall | {overall['recall']:.4f} | {presence['recall']:.4f} |",
        f"| F1 | {overall['f1']:.4f} | {presence['f1']:.4f} |",
        "",
        "Object precision/recall use one-to-one box matches at the IoU threshold. "
        "Accuracy is frame/class presence accuracy, including true negatives; interpret "
        "it alongside precision and recall.",
        "",
        "## Per-class results",
        "",
        "| Class | Accuracy (presence) | Precision (boxes) | Recall (boxes) |",
        "|---|---:|---:|---:|",
    ]
    for label, metrics in report["classes"].items():
        rows.append(
            f"| {label} | {metrics['frame_presence']['accuracy']:.4f} | "
            f"{metrics['objects']['precision']:.4f} | {metrics['objects']['recall']:.4f} |"
        )
    rows.extend(["", "## Limitations", ""])
    rows.extend(f"- {item}" for item in report["limitations"])
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return output, json_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True,
                        help="CSV columns: frame,label,x1,y1,x2,y2 (zero-based frames)")
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("instance/evaluation-report.md"))
    parser.add_argument("--consent-confirmed", action="store_true",
                        help="Confirm all identifiable people in the test footage consented.")
    args = parser.parse_args()
    if not args.consent_confirmed:
        parser.error("--consent-confirmed is required for evaluation footage.")
    if not 0 < args.iou_threshold <= 1:
        parser.error("--iou-threshold must be in (0, 1].")
    from ultralytics import YOLO

    report = evaluate_video(
        args.video, read_annotations(args.annotations), YOLO(args.model),
        iou_threshold=args.iou_threshold, model_name=args.model,
        consent_confirmed=True)
    markdown, json_path = write_report(report, args.output)
    print(f"Evaluation report: {markdown}")
    print(f"Machine-readable metrics: {json_path}")


if __name__ == "__main__":
    main()
