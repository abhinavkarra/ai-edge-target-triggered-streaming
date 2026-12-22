# Edge video detection evaluation

> Template only. No accuracy results are claimed until the evaluator has been
> run against labeled footage. Do not include identifiable footage or personal
> information in a shared report.

## Test protocol

- Test video / dataset:
- Consent confirmed for identifiable participants:
- Number of participants / scenes:
- Model and version:
- Camera altitude, resolution, and frame rate:
- Lighting / weather / motion conditions:
- Annotation method and reviewers:
- IoU threshold: 0.50

## Results

| Metric | Result | Definition |
|---|---:|---|
| Frame/class presence accuracy | Not evaluated | Includes true negatives; may be inflated by sparse classes |
| Object precision | Not evaluated | One-to-one predicted/ground-truth boxes at the IoU threshold |
| Object recall | Not evaluated | Ground-truth boxes matched at the IoU threshold |
| Object F1 | Not evaluated | Harmonic mean of object precision and recall |

Use `python -m edge.evaluate` with the consent-confirmed video and frame-level
CSV annotations to generate measured Markdown and JSON reports. The generated
report includes per-class results and limitations.

## Limitations and interpretation

- The bundled COCO-pretrained YOLO model is not trained on aerial drone footage.
- Small, occluded, distant, or motion-blurred objects may be missed.
- The model's class labels may not match the dataset's taxonomy.
- Frame-presence accuracy can appear high when most frames contain no instance
  of a class; review precision, recall, and per-class counts as well.
- Results do not establish performance outside the tested footage and
  conditions.
