"""HTTP detector backend.

The skill sends the Gemini color JPEG and a free-text target to a small JSON
service; the service returns pixel bboxes. The Gemini registered depth (via
`CameraRgbd`) turns a bbox into a relative bearing/range.

Two HTTP shapes are accepted so the same skill works with either local service:
  * YOLOE `/detect`  {target, conf, image_jpeg_b64} -> {detections:[...]}
  * YOLO sidecar     {images:[{name,b64}], conf}    -> {items:[[...]]}
The request carries both forms; each server ignores the field it does not use.
The fixed-class sidecar returns every class, so its replies are filtered by
target before the state machine sees them.

No scene registry, no MCP detector: those were removed. The MCP transport is
still used elsewhere for navigation/chassis/pose services.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import socket
import time
import urllib.parse
import urllib.request

from ..seek import Detection, TargetState

log = logging.getLogger("object_seek.detectors")


def _unwrap(reply):
    if isinstance(reply, list):
        return reply
    if not isinstance(reply, dict):
        return []
    for _ in range(3):
        if isinstance(reply.get("data"), str):
            try:
                parsed = json.loads(reply["data"])
                if isinstance(parsed, (dict, list)):
                    reply = parsed
                    continue
            except ValueError:
                pass
        if isinstance(reply.get("result"), (dict, list)):
            reply = reply["result"]
            continue
        break
    if isinstance(reply, list):
        return reply
    for key in ("detections", "objects", "value", "items"):
        value = reply.get(key)
        if isinstance(value, list):
            # The YOLO sidecar returns one list per input image:
            # {"items": [[{...}], [{...}]]}. This client sends one image.
            if value and all(isinstance(item, list) for item in value):
                return [box for boxes in value for box in boxes]
            return value
    return []


def parse_detections(reply, max_detections: int = 8) -> list[Detection]:
    """Pure parser for detector responses. Accepts a few common shapes."""
    raw = _unwrap(reply)
    out: list[Detection] = []
    for item in raw[:max(1, int(max_detections))]:
        if not isinstance(item, dict):
            continue
        # The fixed-class YOLO sidecar returns both numeric `cls` and textual
        # `name`. Prefer the textual name; numeric cls must not win here.
        label = item.get("label") or item.get("name")
        if label is None:
            label = item.get("class", item.get("cls", ""))
        label = str(label).strip() if label not in (None, "") else ""
        try:
            score = float(item.get("score", item.get("conf",
                                                     item.get("confidence", 0.0))))
        except (TypeError, ValueError):
            score = 0.0
        bbox = item.get("bbox", item.get("box"))
        if bbox is None and all(key in item for key in ("x1", "y1", "x2", "y2")):
            bbox = [item["x1"], item["y1"], item["x2"], item["y2"]]
        parsed_bbox = None
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                parsed_bbox = tuple(float(v) for v in bbox[:4])
            except (TypeError, ValueError):
                parsed_bbox = None
        if not label or parsed_bbox is None:
            continue
        out.append(Detection(label=str(label), score=score, bbox=parsed_bbox))
    return out


class HttpDetector:
    """POST the current JPEG; accept YOLOE or YOLO-sidecar JSON replies."""

    def __init__(self, perception, url: str, conf: float, timeout_s: float,
                 max_detections: int, frame_dir: str = "", fused_capture=None):
        self.perception = perception
        self.url = str(url)
        self.conf = float(conf)
        self.timeout_s = float(timeout_s)
        self.max_detections = int(max_detections)
        self.frame_dir = (os.path.expandvars(os.path.expanduser(frame_dir))
                          if frame_dir else "")
        self.frame_count = 0
        self.fused_capture = fused_capture
        self._depth_override = None
        # Set when the last detect() could not reach the service. The scan
        # aborts instead of treating a dead detector as "nothing in view".
        self.last_error: str | None = None

    def probe(self) -> tuple[bool, str]:
        """Check the detector port is reachable before any motion starts."""
        parsed = urllib.parse.urlparse(self.url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        timeout = max(0.2, min(2.0, self.timeout_s))
        try:
            with socket.create_connection((host, port), timeout=timeout):
                pass
        except OSError as error:
            return False, f"{self.url} 连不上（{type(error).__name__}: {error}）"
        return True, ""

    def _save_frame(self, jpeg: bytes, target: str,
                    detections: list[Detection]) -> None:
        """Keep the exact JPEG the detector saw, plus what it replied."""
        if not self.frame_dir:
            return
        try:
            os.makedirs(self.frame_dir, exist_ok=True)
            base = os.path.join(
                self.frame_dir,
                "det_%04d_%s" % (self.frame_count, time.strftime("%H%M%S")))
            with open(base + ".jpg", "wb") as handle:
                handle.write(jpeg)
            with open(base + ".json", "w", encoding="utf-8") as handle:
                json.dump({"target": target, "conf": self.conf,
                           "detections": [
                               {"label": det.label, "score": det.score,
                                "bbox": det.bbox} for det in detections]},
                          handle, ensure_ascii=False)
        except Exception as error:  # noqa: BLE001 - saving must not break seeking
            log.warning("保存检测帧失败：%s: %s", type(error).__name__, error)

    def _detect_jpeg(self, jpeg: bytes, target: str) -> list[Detection]:
        self.last_error = None
        self.frame_count += 1
        encoded = base64.b64encode(jpeg).decode("ascii")
        payload = json.dumps({
            "target": str(target),
            "conf": self.conf,
            "max_detections": self.max_detections,
            "image_jpeg_b64": encoded,
            # YOLO sidecar shape (grasp_geometry's 8899 service).
            "images": [{"name": "frame.jpg", "b64": encoded}],
        }).encode()
        request = urllib.request.Request(
            self.url, data=payload, method="POST",
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = json.loads(response.read().decode("utf-8", "replace"))
        except Exception as error:  # noqa: BLE001 - detector errors mean "no detection"
            self.last_error = f"{type(error).__name__}: {error}"
            log.warning("HTTP 检测失败：%s", self.last_error)
            if self.frame_dir:
                self._save_frame(jpeg, str(target), [])
            return []
        detections = parse_detections(raw, self.max_detections)
        if isinstance(raw, dict) and "items" in raw:
            # Fixed-class sidecar: drop the other classes so a potato/tomato
            # in the frame is never mistaken for the requested object.
            wanted = str(target).strip().lower()
            if wanted:
                detections = [
                    det for det in detections
                    if det.label and (wanted == det.label.lower()
                                      or wanted in det.label.lower()
                                      or det.label.lower() in wanted)
                ]
        if self.frame_dir:
            self._save_frame(jpeg, str(target), detections)
        return detections

    def detect(self, target: str) -> list[Detection]:
        self.last_error = None
        self._depth_override = None
        jpeg = self.perception.latest_jpeg()
        if jpeg is None:
            return []
        return self._detect_jpeg(jpeg, target)

    def detect_observation(self, target: str) -> list[Detection]:
        """Scan observation: sweep gripper, detect each raw frame, fuse depth."""
        self.last_error = None
        self._depth_override = None
        jpegs: list[bytes] = []
        if self.fused_capture is not None:
            fused = self.fused_capture.capture()
            if fused is not None:
                jpegs = list(fused.jpegs)
                self._depth_override = fused.depth_m
        if not jpegs:
            jpeg = self.perception.latest_jpeg()
            if jpeg is None:
                return []
            jpegs = [jpeg]
        detections: list[Detection] = []
        for jpeg in jpegs:
            detections.extend(self._detect_jpeg(jpeg, target))
            if self.last_error:
                return []
        return detections

    def localize(self, detection: Detection) -> TargetState | None:
        if detection.bbox is None:
            return None
        if self._depth_override is not None:
            return self.perception.localize(
                detection, depth_m=self._depth_override)
        return self.perception.localize(detection)


def build_detector(config, perception, fused_capture=None):
    """Return the HTTP detector, or None when the config is incomplete."""
    if perception is None:
        log.error("HTTP 检测需要 Gemini RGB-D（perception）")
        return None
    if not config.detector.http_url:
        log.error("detector.http_url 为空")
        return None
    # Frames land next to the scan frames; callers that pass no out_dir still
    # get them under the default root.
    frame_dir = os.path.join(
        os.path.expandvars(os.path.expanduser(
            config.out_dir or "~/.robonix/object_seek/scan")), "detect")
    return HttpDetector(perception, config.detector.http_url,
                        config.detector.conf, config.detector.http_timeout_s,
                        config.detector.max_detections, frame_dir=frame_dir,
                        fused_capture=fused_capture)
