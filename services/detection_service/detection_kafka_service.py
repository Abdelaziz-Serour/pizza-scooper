import os
import json
import math
import cv2
import numpy as np
from kafka import KafkaConsumer, KafkaProducer
from ultralytics import YOLO

from roi_utils import load_rois, draw_rois, is_point_in_roi

# =============== CONFIG =================
KAFKA_BOOTSTRAP = "127.0.0.1:19092"
FRAMES_TOPIC = os.getenv("FRAMES_TOPIC", "frames.raw")
VIOLATIONS_TOPIC = os.getenv("VIOLATIONS_TOPIC", "violations")


MODEL_PATH = os.getenv("MODEL_PATH","./models/pizza_yolo12.pt")
ROIS_PATH = os.getenv("ROIS_PATH","../../config/rois/cam_1_rois.json")
ANNOTATED_ROOT = os.getenv("ANNOTATED_ROOT","../../shared/annotated")

# This FPS is used only as a fallback if time_s is missing in message
DEFAULT_FPS = 25.0

WINDOW_SECONDS = 2.0       # your rule: hand in ROI → pizza within 2s
MIN_FRAMES_BETWEEN_VIOLATIONS = 4  # safety debounce


# ========= SMALL HELPERS =========

def euclidean_dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_roi_center(roi):
    """Compute a single reference point (center) for the ROI."""
    if roi.get("type") == "polygon":
        xs = [p["x"] for p in roi["points"]]
        ys = [p["y"] for p in roi["points"]]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    if roi.get("type") == "rect":
        x1, y1, x2, y2 = roi["x1"], roi["y1"], roi["x2"], roi["y2"]
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    return (0.0, 0.0)


class VideoState:
    """
    Per-video state for streaming detection:
      - recent_events: history of last 2 seconds
      - can_trigger_violation: only true after primary hand enters ROI
      - prev_primary_in_roi: to detect ROI entry edges
      - last_violation_frame: to avoid double-counting frames
      - violations_count: how many violations found for this video so far
    """
    def __init__(self, video_id):
        self.video_id = video_id
        self.recent_events = []
        self.can_trigger_violation = False
        self.prev_primary_in_roi = False
        self.last_violation_frame = -9999
        self.violations_count = 0


def create_consumer():
    consumer = KafkaConsumer(
        FRAMES_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        key_deserializer=lambda v: v.decode("utf-8") if v is not None else None,
        auto_offset_reset="earliest",
        group_id="detection-service",
        enable_auto_commit=True,
    )
    return consumer


def create_producer():
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda v: v.encode("utf-8") if v is not None else None,
    )
    return producer


# ========= CORE PER-FRAME LOGIC =========

def process_frame_for_video(
    state,
    img,
    frame_id,
    time_s,
    model,
    rois,
    main_roi,
    roi_center,
):
    """
    Apply your logic on a single frame for one video.
    Returns list of violation dicts (usually 0 or 1 per frame).
    """
    violations_this_frame = []

    results = model(img)[0]

    hand_dets = []      # list of (cx, cy, bbox)
    scooper_dets = []   # list of (cx, cy, bbox)
    pizza_bboxes = []   # list of (x1,y1,x2,y2)

    # --- parse detections ---
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id] if model.names and cls_id in model.names else str(cls_id)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        label_l = label.lower()
        if label_l == "hand":
            hand_dets.append((cx, cy, (x1, y1, x2, y2)))
        elif label_l == "scooper":
            scooper_dets.append((cx, cy, (x1, y1, x2, y2)))
        elif label_l == "pizza":
            pizza_bboxes.append((x1, y1, x2, y2))

    # If no hands, just push empty event and update state
    if not hand_dets:
        state.recent_events.append({
            "frame_id": frame_id,
            "time_s": time_s,
            "roi_hit": False,
            "scooper_touch_pizza": False,
        })
        # keep only last WINDOW_SECONDS
        min_time = time_s - WINDOW_SECONDS
        state.recent_events = [e for e in state.recent_events if e["time_s"] >= min_time]

        state.prev_primary_in_roi = False
        return violations_this_frame

    # --- A) choose ONLY the nearest hand to the ROI center ---
    nearest_hand = None  # (cx, cy, bbox)
    nearest_dist = float("inf")
    for (cx, cy, bbox) in hand_dets:
        d = euclidean_dist((cx, cy), roi_center)
        if d < nearest_dist:
            nearest_dist = d
            nearest_hand = (cx, cy, bbox)

    primary_cx, primary_cy, primary_bbox = nearest_hand

    # --- B) check if primary hand is in ROI ---
    primary_in_roi = is_point_in_roi((primary_cx, primary_cy), main_roi)

    # Detect ROI enter event (False -> True)
    if primary_in_roi and not state.prev_primary_in_roi:
        # New ROI visit started → allow a violation again
        state.can_trigger_violation = True
        # Reset recent events to just this ROI cycle
        state.recent_events = []

    # --- C) any scooper touching pizza (global) this frame? ---
    scooper_touch_pizza_this_frame = False
    for (sx, sy, sbbox) in scooper_dets:
        for (px1, py1, px2, py2) in pizza_bboxes:
            if px1 <= sx <= px2 and py1 <= sy <= py2:
                scooper_touch_pizza_this_frame = True
                break
        if scooper_touch_pizza_this_frame:
            break

    # Store this frame's summary in 2s history
    state.recent_events.append({
        "frame_id": frame_id,
        "time_s": time_s,
        "roi_hit": primary_in_roi,
        "scooper_touch_pizza": scooper_touch_pizza_this_frame,
    })

    # Remove events outside the time window
    min_time = time_s - WINDOW_SECONDS
    state.recent_events = [e for e in state.recent_events if e["time_s"] >= min_time]

    # --- D) count hands on pizza in this frame ---
    pizza_touching_hands = []
    for (cx, cy, bbox) in hand_dets:
        touching_pizza = False
        for (px1, py1, px2, py2) in pizza_bboxes:
            if px1 <= cx <= px2 and py1 <= cy <= py2:
                touching_pizza = True
                break
        if touching_pizza:
            pizza_touching_hands.append((cx, cy, bbox))

    num_hands_on_pizza = len(pizza_touching_hands)

    # Is primary hand on pizza?
    primary_touching_pizza = False
    for (px1, py1, px2, py2) in pizza_bboxes:
        if px1 <= primary_cx <= px2 and py1 <= primary_cy <= py2:
            primary_touching_pizza = True
            break

    # === VIOLATION CONDITION ===
    #
    # 1) can_trigger_violation == True (primary hand visited ROI after last violation)
    # 2) At least TWO hands on pizza in this frame
    # 3) Primary hand is one of them
    # 4) In last 2s: ROI hits exist AND no scooper->pizza
    #
    if (
        state.can_trigger_violation
        and num_hands_on_pizza >= 2
        and primary_touching_pizza
        and (frame_id - state.last_violation_frame >= MIN_FRAMES_BETWEEN_VIOLATIONS)
    ):
        any_recent_roi_hit = any(e["roi_hit"] for e in state.recent_events)
        any_recent_scooper_pizza = any(e["scooper_touch_pizza"] for e in state.recent_events)

        if any_recent_roi_hit and not any_recent_scooper_pizza:
            # === VIOLATION ===
            state.last_violation_frame = frame_id
            state.can_trigger_violation = False
            state.violations_count += 1

            # Save annotated image
            video_id = state.video_id
            out_dir = os.path.join(ANNOTATED_ROOT, f"{video_id}_violations_stream")
            os.makedirs(out_dir, exist_ok=True)

            img_copy = img.copy()
            draw_rois(img_copy, rois)

            # draw all pizza-touching hands in green
            for (hx, hy, hbbox) in pizza_touching_hands:
                x1h, y1h, x2h, y2h = map(int, hbbox)
                cv2.rectangle(img_copy, (x1h, y1h), (x2h, y2h), (0, 255, 0), 2)

            # highlight primary hand in red
            x1, y1, x2, y2 = map(int, primary_bbox)
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                img_copy,
                f"VIOLATION #{state.violations_count}",
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

            img_filename = f"{frame_id:06d}_violation.jpg"
            out_path = os.path.join(out_dir, img_filename)
            cv2.imwrite(out_path, img_copy)

            violation_event = {
                "video_id": video_id,
                "frame_id": frame_id,
                "timestamp": time_s,
                "num_hands_on_pizza": num_hands_on_pizza,
                "image_path": out_path,
                "violations_count_for_video": state.violations_count,
            }
            violations_this_frame.append(violation_event)

            print(
                f"[VIOLATION] video={video_id} frame={frame_id} t={time_s:.2f}s "
                f"hands_on_pizza={num_hands_on_pizza} total_for_video={state.violations_count}"
            )

    # Update previous ROI flag
    state.prev_primary_in_roi = primary_in_roi

    return violations_this_frame


# ========= MAIN SERVICE LOOP =========

def main():
    # 1) Load ROIs
    rois = load_rois(ROIS_PATH)
    if not rois:
        print(f"ERROR: No ROIs found at {ROIS_PATH}")
        return
    print(f"Loaded {len(rois)} ROIs from {ROIS_PATH}")

    main_roi = rois[0]
    roi_center = get_roi_center(main_roi)
    print(f"Using main ROI center: {roi_center}")

    # 2) Load YOLO model
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: model not found at {MODEL_PATH}")
        return
    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    # 3) Kafka consumer + producer
    consumer = create_consumer()
    producer = create_producer()
    print(f"Detection service subscribed to topic '{FRAMES_TOPIC}'")

    # 4) Per-video states
    video_states = {}

    # 5) Main consume loop
    for msg in consumer:
        # msg.key is video_id (string), msg.value is dict
        video_id = msg.key if isinstance(msg.key, str) else (msg.key.decode("utf-8") if msg.key else "unknown")
        data = msg.value

        frame_id = int(data.get("frame_id", 0))
        time_s = float(data.get("time_s", frame_id / DEFAULT_FPS))
        frame_path = data.get("frame_path")

        if not frame_path or not os.path.exists(frame_path):
            print(f"[WARN] Frame path not found on disk: {frame_path}")
            continue

        # Load the frame
        img = cv2.imread(frame_path)
        if img is None:
            print(f"[WARN] Failed to read frame: {frame_path}")
            continue

        # Fetch or create state for this video
        if video_id not in video_states:
            video_states[video_id] = VideoState(video_id)
            print(f"[INFO] Created new VideoState for video_id={video_id}")

        state = video_states[video_id]

        # Run detection + violation logic
        violations = process_frame_for_video(
            state=state,
            img=img,
            frame_id=frame_id,
            time_s=time_s,
            model=model,
            rois=rois,
            main_roi=main_roi,
            roi_center=roi_center,
        )

        # Publish each violation to Kafka
        for v in violations:
            producer.send(
                VIOLATIONS_TOPIC,
                key=video_id,
                value=v,
            )

        # Optionally flush periodically; you can optimize this later
        producer.flush()

        if frame_id % 50 == 0:
            print(f"[INFO] Processed frame {frame_id} for video={video_id}, "
                  f"total violations so far={state.violations_count}")


if __name__ == "__main__":
    main()
