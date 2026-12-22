# AI-Powered Edge Filtering for Target-Triggered Cloud Streaming

## Browser demo

The website in `public/` runs camera processing on the visitor's device.
Upload a consenting person's reference photo, select electronics detection,
and start the camera. Events stay in memory for the current session.
The optional preview recorder downloads a video to the device and includes
everyone visible in the preview.

The browser demo uses face-api.js and TensorFlow.js COCO-SSD. The Python
demo below uses YOLOv8 and SFace, so detection results can differ.
Model files and library licenses are included under `public/`.

For Vercel, import this repository with the default root directory. The
included `vercel.json` serves `public/` as a static site. Camera access
requires HTTPS or localhost.

For the local Python console, see [DEMO.md](DEMO.md).

The local Python console supports uploaded drone clips and webcam input, live
person/object overlays, event filters, retention controls, performance and
bandwidth analytics, and annotation-based evaluation. See [DEMO.md](DEMO.md)
for cross-platform setup, dataset instructions, and evaluation steps.

##  Overview
This project demonstrates an **Edge AI system** that processes video locally and optionally uploads a JPEG snapshot when a designated target person is confirmed. It does not stream continuous video to AWS.

The project supports a local simulation by default and an opt-in AWS S3
destination for confirmed target snapshots from uploaded drone footage or a
webcam.

---

##  Key Idea
> **Optional cloud transfer is event-triggered and target-only, not continuous video streaming.**

Video is analyzed on this computer. When target identity is confirmed at the edge, the app can upload that target's JPEG snapshot to S3; it does not upload the video or unrelated events.

---

## System Architecture
```
Camera (Drone / Webcam)
↓
Edge AI Processing
(YOLO + Face Verification + Temporal Voting)
↓
Decision Engine
(Target Detected?)
↓
Optional AWS S3 Upload
(Confirmed Target JPEG Only)
```

---

##  Features
- YOLOv8-based person detection
- Frame-by-frame drone video and webcam input
- Person, vehicle, and device event snapshots with date/category filters
- Face-based identity verification
- Temporal voting (70% rule) for stability
- Optional target-triggered AWS S3 JPEG uploads
- Edge-side event storage
- Local cloud simulation by default
- Bandwidth and performance analytics with experiment comparisons
- Annotation-based evaluation reports with explicit consent confirmation
- Per-item data retention controls

---

## Cloud storage
The default cloud simulation writes confirmed target snapshots to the local
`cloud/` directory. To use AWS, enable **Upload confirmed snapshots to AWS
S3** in target-matching mode. Only confirmed target JPEG snapshots are sent;
videos, general person detections, and other events remain local.

Set the bucket and optional object prefix before launching the console:

```bash
export EDGE_S3_BUCKET=your-private-bucket
export EDGE_S3_PREFIX=target-events/
export AWS_DEFAULT_REGION=us-west-2
python -m edge.web_app
```

On Windows PowerShell, use `$env:EDGE_S3_BUCKET`, `$env:EDGE_S3_PREFIX`, and
`$env:AWS_DEFAULT_REGION` instead. Boto3 uses the standard AWS credential
chain, such as an instance/task role or a configured AWS CLI profile; never
put AWS keys in the browser or source code. Grant the identity `s3:PutObject`
and `s3:DeleteObject` for the chosen prefix. For versioned buckets, also grant
`s3:DeleteObjectVersion`; retention deletes the uploaded version when S3
returns its version ID. Payload metrics count JPEG bytes and exclude
HTTP/TLS overhead.

---
```
##  Project Structure

Ai Edge/
├── edge/ # Core edge AI logic
│ ├── edge_computing.py
│ ├── face_matcher.py
│ ├── event_store.py
│ ├── metrics.py
│ ├── evaluate.py
│ └── web_app.py
│
├── targets/ # Target reference images
├── cloud/ # Simulated cloud storage (ignored by git)
├── events/ # Edge-side events (ignored by git)
├── web/ # Local console interface
├── tests/ # Python and browser tests
│
├── yolov8n.pt # YOLOv8 model
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Run the local demo

See [DEMO.md](DEMO.md) for Windows, macOS, and Linux setup; drone footage and
webcam instructions; analytics; evaluation; and test commands.
## 📸 Demo Output

### Target-triggered Snapshot Upload
![Target Streaming](dashboard/Output/output-1.png)

This output illustrates the target-matching flow. When the AWS option is enabled:
- Edge-side identity verification
- Only confirmed target JPEG snapshots are uploaded
- Continuous video and unrelated events are not sent to S3
## 📸 Demo Outputs

### 🎯 Target-Person Triggered Snapshot
![Target Streaming](dashboard/Output/output(target).png)

This output demonstrates:
- Target reference matching at the edge
- An optional JPEG snapshot upload occurs **only after target confirmation**
- No continuous video stream is sent to the cloud

---

### 📱 Non-Target (Electronics) Event Handling
![Electronics Events](dashboard/Output/output(electronics).png)

This output demonstrates:
- Edge-side detection of non-target objects (electronics)
- Events are logged locally at the edge
- Non-target entities are never uploaded to S3
- Only confirmed target snapshots can leave the edge

### ✅  Version Information
```
v1.0.0 — Stable Release
Target-triggered cloud snapshot upload

Edge-side identity verification

Bandwidth-aware filtering
```
### ✅ Future Work (v2.0)
```
Multi-target support

Drone-dataset fine-tuning and tracking
```

### ✅ Academic Relevance
```
This project aligns with concepts in:

Edge Computing

Computer Vision

AI-based Surveillance

Bandwidth Optimization

Distributed Systems
```

### 👤 Author
Abhiram
Undergraduate, Computer Science Engineering


---

