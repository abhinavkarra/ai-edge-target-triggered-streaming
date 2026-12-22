# Local demo and evaluation

## Requirements and setup

The automated test matrix covers Python 3.9, 3.11, and 3.12. Install the
transitively locked application dependencies in a virtual environment.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m edge.web_app
```

### macOS and Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m edge.web_app
```

Open http://127.0.0.1:8766. The first detector run may download YOLO weights
and DeepFace model files. Allow the terminal or IDE running Python to access
the camera when using a webcam.

## Process drone footage or a webcam

Choose **Uploaded drone footage** to upload an MP4, MOV, AVI, MKV, or WebM clip
up to 512 MB. Select **Detect all people**, optionally enable vehicle/device
events, select a YOLO model, label the experiment and test condition, then
click **Start detection**. Uploaded clips default to analyzing every frame
with a 1280-pixel inference size and a 0.25 confidence threshold. This improves
small-object recall at the cost of processing time and can increase false
positives; disable **Analyze every frame** to use the faster latest-frame mode.
The preview shows person and supported-object boxes, and confirmed detections
are saved as local event snapshots.

Choose **YOLO-World · custom labels** to search for comma-separated text
classes such as `person, phone, pen, bag, laptop, car`. Its model weights are
downloaded on first use. The standard YOLOv8 COCO models do not have a pen
class; they support people, cars, phones, laptops, and common bag classes.

Choose **Webcam** to process camera index 0, 1, or 2. Target identity matching
is optional and requires a reference photo of a consenting person. Event
classes include cars, buses, bicycles, motorcycles, trains, boats, traffic
lights, stop signs, supported electronics, and bags (backpacks, handbags, and
suitcases). People are logged as `person` events when event logging is enabled.

The standalone video command is also available:

```bash
python -m edge.edge_computing --video path/to/drone-clip.mp4 --every-frame \
  --confidence 0.25 --image-size 1280
```

The standard YOLOv8 COCO model does not have a pen class. YOLO-World accepts
custom text labels, but neither model guarantees detection of tiny, blurred,
occluded, or distant objects. Target identity matching also requires a clear,
large face; for aerial views, use a detector trained and evaluated for the
specific drone domain and object classes.

## Analytics and experiment comparison

The dashboard reports capture and inference FPS, average and p95 inference
latency, process CPU, raw frame bytes observed, simulated cloud image bytes,
S3 JPEG payload bytes, and estimated bytes saved. Select a model, then name
each experiment and condition before starting to compare runs in the charts.

Cloud storage is simulated on disk by default. To upload only confirmed
target JPEG snapshots to AWS, set `EDGE_S3_BUCKET`, optionally set
`EDGE_S3_PREFIX` and `AWS_DEFAULT_REGION`, configure credentials through the
standard AWS provider chain, then enable the S3 option in target-matching
mode. The app does not upload full video or unrelated event snapshots.
`S3 JPEG payload bytes transferred` excludes HTTP/TLS overhead; localhost
preview traffic is excluded. The savings estimate compares uncompressed
local frame sizes with JPEG payloads, not a measured compressed-network
baseline. Metrics and run history are stored under
`instance/web/`.

For S3 uploads, grant the configured AWS identity `s3:PutObject` and
`s3:DeleteObject` on the selected bucket prefix. Versioned buckets require
`s3:DeleteObjectVersion` to permanently delete the specific uploaded
snapshot version.

## Drone-footage dataset

The [official VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset)
includes video detection/tracking footage with pedestrians, cars, bicycles,
and other aerial-view objects. Its listed VisDrone-VID training archive is
7.53 GB and validation archive is 1.49 GB. Download and extract footage from
the official page, then upload an individual clip in the console. Review the
official terms before use or redistribution.

The bundled YOLO model is not fine-tuned on VisDrone and uses a different class
taxonomy. Small or distant people may be missed. For evaluation-quality
results, use a model trained for the chosen aerial dataset and map its labels
to the annotations.

## Evaluation report

Evaluation needs frame-level bounding-box annotations and footage containing
only consenting participants. Create a CSV with zero-based frame indexes and
pixel coordinates:

```csv
frame,label,x1,y1,x2,y2
0,person,140,80,200,330
1,person,142,81,202,331
```

Generate Markdown and JSON reports:

```bash
python -m edge.evaluate \
  --video path/to/consented-test.mp4 \
  --annotations path/to/labels.csv \
  --model yolov8s.pt \
  --consent-confirmed \
  --output instance/evaluation-report.md
```

The [evaluation report template](docs/evaluation-report-template.md) is a
presentation-ready outline; its metrics are marked unevaluated until measured.
Object precision and recall use one-to-one box matches at IoU 0.5. Object
detection accuracy is reported as N/A because object-level true negatives are
not well-defined. Frame/class presence accuracy includes true negatives and
can be inflated by sparse classes; interpret it alongside precision and
recall. The evaluator refuses to run without `--consent-confirmed` and does
not create fabricated scores when annotations are absent.

## Filters and retention

Use the event date/category filters to browse snapshots. Delete an uploaded
reference photo or video with its delete button, remove individual event
snapshots, or clear all events. Detection must be stopped before stored data
can be deleted. Runtime videos, references, event images, simulated cloud
images, and analytics are local files under `instance/`, `events/`, and
`cloud/`.

## Automated checks

Run Python tests:

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

Run browser tests (Node.js 20+):

```bash
npm install
npm run test:browser
```

GitHub Actions runs the Python suite across Python versions, Node checks across
Node versions, and the web-console smoke tests in Chromium, Firefox, and
WebKit.

Application dependencies are pinned in `requirements.txt` and fully resolved
in `requirements-lock.txt`. Regenerate the lock after changing direct
dependencies with `pip-tools`:

```bash
python -m pip install pip-tools
pip-compile --output-file=requirements-lock.txt requirements.txt
```
