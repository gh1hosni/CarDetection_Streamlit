"""
Car Detection Dashboard
-----------------------
Streamlit interface for:
1. Detecting cars with a trained Ultralytics YOLO model.
2. Classifying each detected car with a trained ResNet50 model.
3. Optionally publishing results to an MQTT broker over TLS.

Place the two trained model files in the ./models directory:
- best_car_detector.pt
- final_car_classifier_v3.pth   (falls back to v2, then final_car_classifier.pth)

Run:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms
from ultralytics import YOLO
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
import av

# ---------------------------------------------------------------------------
# 1. Application configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Car Detection & Classification",
    page_icon="🚘",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
DETECTOR_PATH = MODEL_DIR / "best_car_detector.pt"
# Use the newest classifier found in ./models (v3, then v2, then the original).
CLASSIFIER_PATH = next(
    (MODEL_DIR / name for name in (
        "final_car_classifier_v3.pth",
        "final_car_classifier_v2.pth",
        "final_car_classifier.pth",
    ) if (MODEL_DIR / name).is_file()),
    MODEL_DIR / "final_car_classifier_v3.pth",
)

# Fallback class names. Normally the names are read from the classifier
# checkpoint, so the order remains consistent with the training labels.
DEFAULT_CLASS_NAMES = [
    "Jeep - Wrangler",
    "smart - smart fortwo",
    "Mitsubishi - Pajero",
    "Toyota - Camry",
    "Buck - Lacrosse",
    "Volkswagen - Golf",
    "Volkswagen - Volkswagen CC",
    "Benz - Benz GLK Class",
    "Benz - Benz E Class",
    "Audi - Audi A4L",
    "Audi - Audi A8L",
    "BWM - BWM 3 Series",
    "BWM - BWM 5 Series",
    "Skoda - Octavia",
    "Honda - Civic",
    "Volvo - Volvo XC60",
    "Volvo - Volvo XC90 abroad version",
    "Roewe - Roewe 550",
    "Chevy - Cruze sedan",
    "Citroen - Citroen C5",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Use horizontal-flip test-time augmentation (average of crop + mirrored crop).
USE_FLIP_TTA = True


def build_classifier_transform(img_size: int) -> transforms.Compose:
    """
    Classifier preprocessing: resize to the input size the model was trained
    with (read from the checkpoint), convert to tensor, normalize with
    ImageNet channel statistics.
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_classifier(architecture: str, num_classes: int) -> nn.Module:
    """Recreate the classifier architecture used during training."""
    if architecture == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif architecture == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    elif architecture == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported classifier architecture: {architecture}")
    return model


# ---------------------------------------------------------------------------
# 2. Model loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the trained YOLO and ResNet50 models...")
def load_models():
    """Load both trained models once and reuse them across Streamlit reruns."""
    missing = [str(p) for p in (DETECTOR_PATH, CLASSIFIER_PATH) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "The following model file(s) are missing:\n" + "\n".join(missing)
        )

    # YOLO loads the detector architecture and trained weights from its .pt file.
    detector = YOLO(str(DETECTOR_PATH))

    # The saved classifier checkpoint in this project contains:
    # model_state_dict, class_names, num_classes, and test_accuracy.
    checkpoint = torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        class_names = checkpoint.get("class_names", DEFAULT_CLASS_NAMES)
        num_classes = int(checkpoint.get("num_classes", len(class_names)))
        # v2 checkpoints also store the accuracy with flip TTA.
        if USE_FLIP_TTA and checkpoint.get("test_accuracy_tta") is not None:
            saved_accuracy = checkpoint.get("test_accuracy_tta")
        else:
            saved_accuracy = checkpoint.get("test_accuracy")
        # v2 checkpoints store how the model must be used; the defaults
        # reproduce the original v1 behaviour (ResNet50, 224 px, no padding).
        architecture = checkpoint.get("architecture", "resnet50")
        img_size = int(checkpoint.get("img_size", 224))
        box_padding = float(checkpoint.get("box_padding", 0.0))
    else:
        # Also support a plain state_dict if the model was saved that way.
        state_dict = checkpoint
        class_names = DEFAULT_CLASS_NAMES
        num_classes = len(class_names)
        saved_accuracy = None
        architecture, img_size, box_padding = "resnet50", 224, 0.0

    if num_classes != len(class_names):
        raise ValueError(
            f"Checkpoint inconsistency: num_classes={num_classes}, "
            f"but {len(class_names)} class names were found."
        )

    # Recreate the classifier architecture used in training.
    classifier = build_classifier(architecture, num_classes)
    classifier.load_state_dict(state_dict, strict=True)
    classifier.to(DEVICE)
    classifier.eval()

    # Keep the preprocessing settings with the model so every caller
    # (image upload and live webcam) uses the values from the checkpoint.
    classifier.preprocess = build_classifier_transform(img_size)
    classifier.box_padding = box_padding
    classifier.img_size = img_size
    classifier.architecture = architecture

    return detector, classifier, list(class_names), saved_accuracy


# ---------------------------------------------------------------------------
# 3. Vehicle classification
# ---------------------------------------------------------------------------

def classify_vehicles(
    crops: list[Image.Image],
    classifier: nn.Module,
    class_names: list[str],
    use_tta: bool = USE_FLIP_TTA,
) -> list[tuple[str, float]]:
    """
    Classify several car crops in ONE forward pass (much faster than one
    call per car). Returns (class name, softmax confidence) for each crop.
    """
    if not crops:
        return []

    batch = torch.stack([classifier.preprocess(c.convert("RGB")) for c in crops]).to(DEVICE)

    with torch.inference_mode():
        probabilities = torch.softmax(classifier(batch), dim=1)
        if use_tta:
            # Average with the prediction on the mirrored crops.
            flipped = torch.softmax(classifier(torch.flip(batch, dims=[3])), dim=1)
            probabilities = (probabilities + flipped) / 2
        confidences, indices = probabilities.max(dim=1)

    return [
        (class_names[int(i)], float(c))
        for i, c in zip(indices.tolist(), confidences.tolist())
    ]


def classify_vehicle(
    crop: Image.Image,
    classifier: nn.Module,
    class_names: list[str],
) -> tuple[str, float]:
    """Return the predicted class name and its softmax confidence."""
    return classify_vehicles([crop], classifier, class_names)[0]


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# 4. Detection + classification pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    image: Image.Image,
    detector: YOLO,
    classifier: nn.Module,
    class_names: list[str],
    detection_threshold: float,
    classification_threshold: float,
    yolo_imgsz: int = 640,
    use_tta: bool = USE_FLIP_TTA,
    previous_detections: list[dict[str, Any]] | None = None,
    reclassify: bool = True,
):
    """
    Detect vehicles, crop each detected bounding box, classify the crops,
    and draw the final predicted class and confidence on a copy of the image.

    Live mode speed-up: when reclassify is False, a car whose box overlaps a
    box from the previous frame (IoU >= 0.3) keeps its previous label instead
    of running the classifier again. New cars are always classified.
    """
    original = image.convert("RGB")
    image_array = np.asarray(original)

    # YOLO returns a list of result objects. This app processes one image
    # at a time, so the first result is used.
    prediction = detector.predict(
        source=image_array,
        conf=detection_threshold,
        imgsz=yolo_imgsz,
        half=DEVICE.type == "cuda",
        verbose=False,
    )[0]

    annotated = original.copy()
    draw = ImageDraw.Draw(annotated)
    detections: list[dict[str, Any]] = []

    if prediction.boxes is None or len(prediction.boxes) == 0:
        return annotated, detections

    image_width, image_height = original.size
    pad = getattr(classifier, "box_padding", 0.0)

    boxes = []          # (left, top, right, bottom, detector_confidence)
    results = []        # (predicted_name, class_confidence) or None
    to_classify = []    # indices of boxes that need the classifier
    crops = []

    for box in prediction.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        detector_confidence = float(box.conf[0].item())

        # Keep crop coordinates inside the image boundaries.
        left = max(0, min(image_width - 1, int(round(x1))))
        top = max(0, min(image_height - 1, int(round(y1))))
        right = max(left + 1, min(image_width, int(round(x2))))
        bottom = max(top + 1, min(image_height, int(round(y2))))
        boxes.append((left, top, right, bottom, detector_confidence))

        # Reuse the label of the same car from the previous frame if allowed.
        reused = None
        if not reclassify and previous_detections:
            best = max(
                previous_detections,
                key=lambda d: box_iou(
                    (left, top, right, bottom),
                    (d["bbox_x1"], d["bbox_y1"], d["bbox_x2"], d["bbox_y2"]),
                ),
            )
            if box_iou(
                (left, top, right, bottom),
                (best["bbox_x1"], best["bbox_y1"], best["bbox_x2"], best["bbox_y2"]),
            ) >= 0.3:
                reused = (best["predicted_class"], best["classification_confidence"])
        results.append(reused)

        if reused is None:
            # The classifier was trained on boxes with a small margin around
            # the car, so the crop is padded by box_padding on each side.
            # The drawn rectangle and reported bbox stay the original YOLO box.
            pad_x = pad * (right - left)
            pad_y = pad * (bottom - top)
            crop_box = (
                max(0, int(round(left - pad_x))),
                max(0, int(round(top - pad_y))),
                min(image_width, int(round(right + pad_x))),
                min(image_height, int(round(bottom + pad_y))),
            )
            to_classify.append(len(boxes) - 1)
            crops.append(original.crop(crop_box))

    # Classify all new crops in a single batch.
    for idx, result in zip(to_classify, classify_vehicles(crops, classifier, class_names, use_tta)):
        results[idx] = result

    for (left, top, right, bottom, detector_confidence), (predicted_name, class_confidence) in zip(boxes, results):
        # Low-confidence predictions are explicitly marked as uncertain.
        displayed_name = (
            predicted_name
            if class_confidence >= classification_threshold
            else "Unknown - Low confidence"
        )

        color = "lime" if displayed_name != "Unknown - Low confidence" else "orange"
        label = f"{displayed_name} ({class_confidence:.0%})"

        # Draw the detected vehicle rectangle and its classification label.
        draw.rectangle((left, top, right, bottom), outline=color, width=4)
        text_y = max(0, top - 24)
        draw.text((left, text_y), label, fill=color)

        detections.append({
            "vehicle": displayed_name,
            "predicted_class": predicted_name,
            "yolo_confidence": round(detector_confidence, 4),
            "classification_confidence": round(class_confidence, 4),
            "bbox_x1": left,
            "bbox_y1": top,
            "bbox_x2": right,
            "bbox_y2": bottom,
        })

    return annotated, detections


# ---------------------------------------------------------------------------
# 5. MQTT publication
# ---------------------------------------------------------------------------

def publish_mqtt(
    payload: dict,
    host: str,
    port: int,
    username: str,
    password: str,
    topic: str,
) -> tuple[bool, str]:
    """
    Publish one JSON result to an MQTT broker using TLS.
    Credentials are entered in the Streamlit sidebar and are not written
    into the source code.
    """
    try:
        import paho.mqtt.client as mqtt

        # Paho MQTT 2.x uses CallbackAPIVersion; older releases do not.
        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        except (AttributeError, TypeError):
            client = mqtt.Client()

        client.username_pw_set(username, password)
        client.tls_set()  # Uses the operating system's trusted CA certificates.

        client.connect(host, int(port), keepalive=30)
        client.loop_start()

        message = client.publish(
            topic,
            json.dumps(payload, ensure_ascii=False),
            qos=1,
        )
        message.wait_for_publish(timeout=10)
        client.loop_stop()
        client.disconnect()

        if message.rc != mqtt.MQTT_ERR_SUCCESS:
            return False, f"MQTT publish returned error code {message.rc}"

        return True, "Message published successfully."
    except Exception as exc:
        return False, f"MQTT error: {exc}"


# ---------------------------------------------------------------------------
# 6. Real-time webcam video processor
# ---------------------------------------------------------------------------

class LiveCarVideoProcessor(VideoProcessorBase):
    """
    Run the existing YOLO + ResNet50 pipeline on every webcam frame.

    WebRTC calls recv() in a background worker. This class therefore keeps
    shared model access and live statistics protected with locks.
    """

    def __init__(
        self,
        detector: YOLO,
        classifier: nn.Module,
        class_names: list[str],
        detection_threshold: float,
        classification_threshold: float,
        mqtt_config: dict[str, Any] | None = None,
        yolo_imgsz: int = 416,
        classify_every: int = 5,
        use_tta: bool = False,
    ):
        # Reuse the models already loaded by the dashboard.
        self.detector = detector
        self.classifier = classifier
        self.class_names = class_names
        self.detection_threshold = detection_threshold
        self.classification_threshold = classification_threshold

        # Live speed settings:
        # - YOLO runs on a smaller input size than for uploaded photos.
        # - The classifier only re-runs every `classify_every` frames; in
        #   between, each tracked car keeps its last label (new cars are
        #   still classified immediately).
        # - Flip TTA is off by default in live mode (it doubles classifier cost).
        self.yolo_imgsz = yolo_imgsz
        self.classify_every = max(1, int(classify_every))
        self.use_tta = use_tta
        self.frame_index = 0

        # A lock prevents simultaneous frame inference on the same models.
        self.inference_lock = threading.Lock()

        # Protect values read by Streamlit while the WebRTC worker updates them.
        self.stats_lock = threading.Lock()
        self.latest_detections: list[dict[str, Any]] = []
        self.frames_processed = 0
        self.processing_seconds = 0.0
        self.mqtt_status = "MQTT is disabled for live mode."
        self.last_publish_time = 0.0

        # Keep one MQTT connection alive for the video session, rather than
        # opening a new connection for every frame.
        self.mqtt_client = None
        self.mqtt_topic = None
        if mqtt_config and mqtt_config.get("enabled"):
            self._connect_mqtt(mqtt_config)

    def _connect_mqtt(self, config: dict[str, Any]) -> None:
        """Connect to the configured MQTT broker over TLS."""
        try:
            import paho.mqtt.client as mqtt

            # Support both Paho MQTT 2.x and older versions.
            try:
                client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            except (AttributeError, TypeError):
                client = mqtt.Client()

            client.username_pw_set(config["username"], config["password"])
            client.tls_set()  # Use the system's trusted CA certificates.
            client.connect(config["host"], int(config["port"]), keepalive=30)
            client.loop_start()

            self.mqtt_client = client
            self.mqtt_topic = config["topic"]
            self.mqtt_status = "Connected; waiting for a vehicle detection."
        except Exception as exc:
            self.mqtt_status = f"MQTT connection failed: {exc}"
            self.mqtt_client = None

    def _publish_detections(self, detections: list[dict[str, Any]]) -> None:
        """
        Publish a JSON batch no more often than once every five seconds.

        Publishing is skipped when no vehicles are detected, avoiding empty
        messages and preventing a flood of repeated frame-level messages.
        """
        if self.mqtt_client is None or not detections:
            return

        current_time = time.time()
        if current_time - self.last_publish_time < 5.0:
            return

        payload = {
            "event": "live_car_detection",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "detections": detections,
        }

        try:
            result = self.mqtt_client.publish(
                self.mqtt_topic,
                json.dumps(payload, ensure_ascii=False),
                qos=1,
            )
            if result.rc == 0:
                self.last_publish_time = current_time
                self.mqtt_status = f"Live detection batch sent to {self.mqtt_topic}."
            else:
                self.mqtt_status = f"MQTT publish returned code {result.rc}."
        except Exception as exc:
            self.mqtt_status = f"MQTT publish failed: {exc}"

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Process one camera frame and return it with detection annotations."""
        frame_start = time.time()

        # WebRTC frames arrive as AV objects. Convert to BGR, then to RGB
        # because the shared inference pipeline expects a PIL RGB image.
        frame_bgr = frame.to_ndarray(format="bgr24")
        frame_rgb = frame_bgr[:, :, ::-1].copy()
        pil_frame = Image.fromarray(frame_rgb)

        try:
            with self.stats_lock:
                previous = list(self.latest_detections)

            reclassify = self.frame_index % self.classify_every == 0
            self.frame_index += 1

            with self.inference_lock:
                annotated_image, detections = run_pipeline(
                    image=pil_frame,
                    detector=self.detector,
                    classifier=self.classifier,
                    class_names=self.class_names,
                    detection_threshold=self.detection_threshold,
                    classification_threshold=self.classification_threshold,
                    yolo_imgsz=self.yolo_imgsz,
                    use_tta=self.use_tta,
                    previous_detections=previous,
                    reclassify=reclassify,
                )

            elapsed = time.time() - frame_start

            # Update live statistics for the dashboard panel.
            with self.stats_lock:
                self.latest_detections = detections
                self.frames_processed += 1
                self.processing_seconds = elapsed

            # MQTT is independent of the video output; send at a controlled rate.
            self._publish_detections(detections)

            # Convert the annotated RGB image back to BGR for WebRTC.
            annotated_rgb = np.asarray(annotated_image)
            annotated_bgr = annotated_rgb[:, :, ::-1].copy()
            return av.VideoFrame.from_ndarray(annotated_bgr, format="bgr24")

        except Exception as exc:
            self.mqtt_status = f"Video frame processing error: {exc}"
            # Return the original frame so a single error does not end video.
            return frame

    def get_stats(self) -> dict[str, Any]:
        """Return a safe snapshot of current live values."""
        with self.stats_lock:
            return {
                "frames_processed": self.frames_processed,
                "processing_seconds": self.processing_seconds,
                "detections": list(self.latest_detections),
                "mqtt_status": self.mqtt_status,
            }

    def __del__(self):
        """Attempt to close the MQTT connection when the video processor ends."""
        try:
            if self.mqtt_client is not None:
                self.mqtt_client.loop_stop()
                self.mqtt_client.disconnect()
        except Exception:
            pass




# ---------------------------------------------------------------------------
# 7. Dashboard interface
# ---------------------------------------------------------------------------

st.title("🚘 Car Detection & Classification")
st.caption(
    "YOLOv8 vehicle detection · ResNet50 make/model classification · MQTT/EMQX"
)

with st.sidebar:
    st.header("⚙️ Settings")
    st.write(f"**Compute device:** `{DEVICE}`")
    st.write(f"**Detector:** `{DETECTOR_PATH.name}`")
    st.write(f"**Classifier:** `{CLASSIFIER_PATH.name}`")
    st.write(f"**Flip TTA:** {'on' if USE_FLIP_TTA else 'off'}")

    detection_threshold = st.slider(
        "YOLO detection confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Minimum confidence required for YOLO to keep a detected vehicle.",
    )
    classification_threshold = st.slider(
        "Classification confidence",
        min_value=0.05,
        max_value=0.99,
        value=0.50,
        step=0.05,
        help="Predictions below this value are displayed as low confidence.",
    )

    st.divider()
    st.subheader("⚡ Live camera speed")
    live_yolo_imgsz = st.select_slider(
        "YOLO input size (live)",
        options=[256, 320, 416, 512, 640],
        value=416 if DEVICE.type == "cuda" else 320,
        help="Smaller = faster, but small/far cars may be missed.",
    )
    live_classify_every = st.slider(
        "Re-classify every N frames",
        min_value=1,
        max_value=15,
        value=5,
        help="Cars keep their label between classifications. Higher = faster.",
    )
    live_use_tta = st.toggle(
        "Flip TTA in live mode",
        value=False,
        help="Slightly more accurate, but doubles the classifier cost.",
    )
    st.caption("Change these before pressing Start (restart the camera to apply).")

    st.divider()
    st.subheader("📡 MQTT / EMQX")
    mqtt_enabled = st.toggle("Enable MQTT publishing", value=False)
    mqtt_host = st.text_input(
        "Broker hostname",
        value="h1ab6164.ala.eu-central-1.emqxsl.com",
        disabled=not mqtt_enabled,
    )
    mqtt_port = st.number_input(
        "TLS port",
        min_value=1,
        max_value=65535,
        value=8883,
        disabled=not mqtt_enabled,
    )
    mqtt_topic = st.text_input(
        "MQTT topic",
        value="cardetection/detections",
        disabled=not mqtt_enabled,
        help="Change this to the exact topic expected by your MQTT subscriber.",
    )
    mqtt_username = st.text_input(
        "MQTT username",
        value="",
        disabled=not mqtt_enabled,
    )
    mqtt_password = st.text_input(
        "MQTT password",
        value="",
        type="password",
        disabled=not mqtt_enabled,
    )
    st.caption("Credentials are used at runtime and are not saved in this app.")

# Load both networks and show a clear error if model files are not in place.
try:
    detector_model, classifier_model, class_names, saved_accuracy = load_models()
except Exception as exc:
    st.error(f"Could not load the models: {exc}")
    st.info(
        "Create a folder named `models` next to app.py and place "
        "`best_car_detector.pt` and `final_car_classifier_v3.pth` "
        "(or an older classifier file) inside it."
    )
    st.stop()

# Header metrics describe the loaded system, not live predictions.
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Vehicle classes", len(class_names))
metric2.metric("Classifier test accuracy", (
    f"{float(saved_accuracy) * 100:.2f}%"
    if saved_accuracy is not None and float(saved_accuracy) <= 1
    else (f"{float(saved_accuracy):.2f}%" if saved_accuracy is not None else "Not recorded")
))
metric3.metric("Inference device", "GPU (CUDA)" if DEVICE.type == "cuda" else "CPU")
st.caption(
    f"Classifier: {classifier_model.architecture} · input {classifier_model.img_size}px · "
    f"box padding {classifier_model.box_padding:.0%} · flip TTA {'on' if USE_FLIP_TTA else 'off'}"
)


st.divider()
st.subheader("📷 Real-time webcam detection")
st.write(
    "Start your webcam to detect cars continuously. YOLO finds each vehicle, "
    "then ResNet50 predicts its manufacturer and model."
)

# Live mode uses the same MQTT values entered in the sidebar. MQTT is optional.
live_mqtt_config = None
if mqtt_enabled:
    if mqtt_host and mqtt_username and mqtt_password and mqtt_topic:
        live_mqtt_config = {
            "enabled": True,
            "host": mqtt_host,
            "port": int(mqtt_port),
            "username": mqtt_username,
            "password": mqtt_password,
            "topic": mqtt_topic,
        }
    else:
        st.warning(
            "MQTT is enabled, but enter the broker hostname, username, "
            "password, and topic in the sidebar before starting live publishing."
        )

# The browser asks for camera permission when the user starts the stream.
# Localhost is supported directly; remote deployments generally need HTTPS.
live_context = webrtc_streamer(
    key="car-detection-live-webcam",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=lambda: LiveCarVideoProcessor(
        detector=detector_model,
        classifier=classifier_model,
        class_names=class_names,
        detection_threshold=detection_threshold,
        classification_threshold=classification_threshold,
        mqtt_config=live_mqtt_config,
        yolo_imgsz=live_yolo_imgsz,
        classify_every=live_classify_every,
        use_tta=live_use_tta,
    ),
    # A 640x480 camera stream is plenty for detection and much lighter
    # to decode, process, draw and send back than HD.
    media_stream_constraints={
        "video": {
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "frameRate": {"ideal": 15, "max": 20},
        },
        "audio": False,
    },
    async_processing=True,
)

# Refresh the status panel periodically while the video is active.
# The video itself is processed continuously by the WebRTC component.
@st.fragment(run_every=1.0)
def show_live_status():
    if live_context.video_processor is None:
        st.info("Use the Start button above and allow browser camera access.")
        return

    live_stats = live_context.video_processor.get_stats()
    stat_col1, stat_col2 = st.columns(2)
    stat_col1.metric("Frames processed", live_stats["frames_processed"])
    stat_col2.metric(
        "Processing time per frame",
        f'{live_stats["processing_seconds"] * 1000:.0f} ms',
    )

    if live_stats["detections"]:
        st.success(
            f'{len(live_stats["detections"])} vehicle(s) in the latest frame.'
        )
        st.dataframe(
            pd.DataFrame(live_stats["detections"]),
            use_container_width=True,
            hide_index=True,
        )
    elif live_context.state.playing:
        st.info("Camera is running. No vehicles detected in the latest frame.")

    if mqtt_enabled:
        st.caption(f'MQTT status: {live_stats["mqtt_status"]}')

show_live_status()


st.divider()
st.subheader("📤 Upload vehicle images")
uploaded_files = st.file_uploader(
    "Choose one or more JPG, JPEG or PNG images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if uploaded_files:
    if st.button("▶ Run detection and classification", type="primary", use_container_width=True):
        all_rows = []
        mqtt_messages = []

        progress = st.progress(0, text="Starting image processing...")
        result_tabs = st.tabs([f"Image {i + 1}" for i in range(len(uploaded_files))])

        for index, uploaded_file in enumerate(uploaded_files):
            try:
                image = Image.open(uploaded_file).convert("RGB")
                start_time = time.time()

                annotated_image, detections = run_pipeline(
                    image=image,
                    detector=detector_model,
                    classifier=classifier_model,
                    class_names=class_names,
                    detection_threshold=detection_threshold,
                    classification_threshold=classification_threshold,
                )

                elapsed = time.time() - start_time

                with result_tabs[index]:
                    left_col, right_col = st.columns(2)
                    with left_col:
                        st.image(image, caption="Original image", use_container_width=True)
                    with right_col:
                        st.image(
                            annotated_image,
                            caption="Detection and classification",
                            use_container_width=True,
                        )

                    st.write(f"**File:** {uploaded_file.name}")
                    st.write(f"**Processing time:** {elapsed:.2f} seconds")

                    if detections:
                        st.success(f"{len(detections)} vehicle(s) detected.")
                        st.dataframe(
                            pd.DataFrame(detections),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.warning("No vehicles were detected in this image.")

                for detection_number, detection in enumerate(detections, start=1):
                    row = {
                        "image": uploaded_file.name,
                        "detection": detection_number,
                        **detection,
                        "processing_time_seconds": round(elapsed, 3),
                    }
                    all_rows.append(row)

                    mqtt_messages.append({
                        "event": "car_detection",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "image_name": uploaded_file.name,
                        "detection": detection_number,
                        **detection,
                    })

            except Exception as exc:
                with result_tabs[index]:
                    st.error(f"Could not process {uploaded_file.name}: {exc}")

            progress.progress(
                (index + 1) / len(uploaded_files),
                text=f"Processed {index + 1} of {len(uploaded_files)} image(s)",
            )

        st.session_state["last_results"] = all_rows
        st.session_state["last_mqtt_messages"] = mqtt_messages

        st.divider()
        st.subheader("📊 Processing summary")
        total_detections = len(all_rows)
        summary1, summary2 = st.columns(2)
        summary1.metric("Images processed", len(uploaded_files))
        summary2.metric("Vehicles detected", total_detections)

        if all_rows:
            st.dataframe(pd.DataFrame(all_rows), use_container_width=True, hide_index=True)
            csv_data = pd.DataFrame(all_rows).to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download results as CSV",
                data=csv_data,
                file_name="car_detection_results.csv",
                mime="text/csv",
            )
        else:
            st.info("No vehicle detections were produced, so there are no rows to export.")

        # Publish each detected vehicle as one JSON message. The dashboard
        # only attempts publication when the user explicitly enables MQTT.
        if mqtt_enabled:
            if not mqtt_host or not mqtt_username or not mqtt_password or not mqtt_topic:
                st.error("Enter the broker hostname, username, password and topic first.")
            elif mqtt_messages:
                st.subheader("📡 MQTT publication")
                published = 0
                for payload in mqtt_messages:
                    ok, detail = publish_mqtt(
                        payload=payload,
                        host=mqtt_host,
                        port=int(mqtt_port),
                        username=mqtt_username,
                        password=mqtt_password,
                        topic=mqtt_topic,
                    )
                    if ok:
                        published += 1
                    else:
                        st.error(detail)
                        break

                if published == len(mqtt_messages):
                    st.success(f"Successfully published {published} message(s) to `{mqtt_topic}`.")
                elif published:
                    st.warning(f"Published {published} of {len(mqtt_messages)} message(s).")
            else:
                st.info("No detections to publish.")

else:
    st.info("Start the webcam for live detection, or upload one or more images for photo-based detection.")

# Keep the last completed result available after Streamlit reruns.
if "last_results" in st.session_state and not uploaded_files:
    st.subheader("Previous run")
    previous = st.session_state["last_results"]
    if previous:
        st.dataframe(pd.DataFrame(previous), use_container_width=True, hide_index=True)
