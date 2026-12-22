"""Local event snapshots, metadata, and optional target uploads to S3."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import boto3
import cv2
from botocore.exceptions import BotoCoreError, ClientError


class EventStore:
    def __init__(self, events_dir, cloud_dir, s3_bucket=None, s3_prefix="", s3_client=None):
        self.events_dir = Path(events_dir)
        self.cloud_dir = Path(cloud_dir)
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix.strip("/")
        self.s3_client = s3_client
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.cloud_dir.mkdir(parents=True, exist_ok=True)

    def _s3_client(self):
        if self.s3_client is None:
            self.s3_client = boto3.client("s3")
        return self.s3_client

    def save(self, label, confidence, image, cloud=False):
        event_id = uuid.uuid4().hex
        image_name = f"{event_id}.jpg"
        event_path = self.events_dir / image_name
        cloud_path = self.cloud_dir / image_name
        cloud_backend = None
        cloud_bucket = None
        cloud_key = None
        cloud_version_id = None
        cloud_bytes = 0

        if cloud:
            encoded_ok, encoded_image = cv2.imencode(".jpg", image)
            if not encoded_ok:
                raise OSError("Could not encode event image")
            image_bytes = encoded_image.tobytes()
            event_path.write_bytes(image_bytes)
            cloud_bytes = len(image_bytes)
            if self.s3_bucket:
                cloud_backend = "s3"
                cloud_bucket = self.s3_bucket
                cloud_key = f"{self.s3_prefix + '/' if self.s3_prefix else ''}{image_name}"
                try:
                    response = self._s3_client().put_object(
                        Bucket=cloud_bucket,
                        Key=cloud_key,
                        Body=image_bytes,
                        ContentType="image/jpeg",
                    )
                except (BotoCoreError, ClientError) as error:
                    event_path.unlink(missing_ok=True)
                    raise OSError(
                        f"Could not upload target snapshot to s3://{cloud_bucket}/{cloud_key}: {error}"
                    ) from error
                cloud_version_id = response.get("VersionId")
            else:
                cloud_backend = "simulated"
                cloud_path.write_bytes(image_bytes)
        elif not cv2.imwrite(str(event_path), image):
            raise OSError("Could not save event image")

        record = {
            "id": event_id,
            "label": label,
            "confidence": round(float(confidence), 4),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "image": image_name,
            "cloud": cloud,
            "cloud_backend": cloud_backend,
            "cloud_bucket": cloud_bucket,
            "cloud_key": cloud_key,
            "cloud_version_id": cloud_version_id,
            "event_bytes": event_path.stat().st_size,
            "cloud_bytes": cloud_bytes,
        }
        temporary = self.events_dir / f"{event_id}.tmp"
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(self.events_dir / f"{event_id}.json")
        return record


def delete_cloud_object(record, s3_client=None):
    if not isinstance(record, dict):
        raise ValueError("Event metadata must be a JSON object.")
    if record.get("cloud_backend") != "s3":
        return
    bucket = record.get("cloud_bucket")
    key = record.get("cloud_key")
    if not bucket or not key:
        raise ValueError("S3 event metadata is missing its bucket or object key.")
    request = {"Bucket": bucket, "Key": key}
    version_id = record.get("cloud_version_id")
    if version_id:
        request["VersionId"] = version_id
    try:
        client = s3_client if s3_client is not None else boto3.client("s3")
        client.delete_object(**request)
    except (BotoCoreError, ClientError) as error:
        raise OSError(f"Could not delete S3 snapshot s3://{bucket}/{key}: {error}") from error
