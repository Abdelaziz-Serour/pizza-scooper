import os
import math
import cv2
from ultralytics import YOLO

from roi_utils import load_rois, draw_rois, is_point_in_roi

# ========= CONFIG =========
VIDEO_ID = "Sah_w_b3dha_ghalt"
FRAMES_DIR = f"../../shared/frames/{VIDEO_ID}"
MODEL_PATH = "./models/pizza_yolo12.pt"
ROIS_PATH = "../../config/rois/cam_1_rois.json"
OUT_DIR = f"../../shared/annotated/{VIDEO_ID}_violations_simple"

FPS = 25.0

# Your rule: 2 seconds window
WINDOW_SECONDS = 2.0

# Still keep a frame gap safety, but main guard is ROI cycle flag
MIN_FRAMES_BETWEEN_VIOLATIONS = 4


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

    # fallback
    return (0.0, 0.0)


def main():
    # 1) Check frames folder
    if not os.path.exists(FRAMES_DIR):
        print(f"ERROR: Frames folder not found: {FRAMES_DIR}")
        return

    # 2) Load ROIs
    rois = load_rois(ROIS_PATH)
    if not rois:
        print("ERROR: No ROIs loaded. Check JSON.")
        return
    print(f"Loaded {len(rois)} ROIs.")

    # Assume 1 main ROI (protein tray)
    main_roi = rois[0]
    roi_center = get_roi_center(main_roi)
    print(f"ROI center (approx): {roi_center}")

    # 3) Load YOLO model
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        return
    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    # 4) Prepare frame list
    frame_files = sorted(
        [f for f in os.listdir(FRAMES_DIR) if f.lower().endswith(".jpg")]
    )
    print(f"Found {len(frame_files)} frames.")

    os.makedirs(OUT_DIR, exist_ok=True)

    # 5) Sliding window of recent events (2s history)
    recent_events = []

    violations = []
    last_violation_frame = -9999

    # 🔑 New state:
    can_trigger_violation = False      # only true after primary hand enters ROI
    prev_primary_in_roi = False        # track ROI enter/exit of primary hand

    # 6) Loop frames
    for idx, fname in enumerate(frame_files):
        frame_path = os.path.join(FRAMES_DIR, fname)
        frame_id = int(os.path.splitext(fname)[0])  # "000350" -> 350
        time_s = frame_id / FPS

        img = cv2.imread(frame_path)
        if img is None:
            print(f"WARNING: cannot read frame {frame_path}")
            continue

        results = model(img)[0]

        hand_dets = []      # (cx, cy, bbox)
        scooper_dets = []   # (cx, cy, bbox)
        pizza_bboxes = []   # (x1,y1,x2,y2)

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

        if not hand_dets:
            # No hands: just push an event with no ROI/scooper and continue
            recent_events.append({
                "frame_id": frame_id,
                "time_s": time_s,
                "roi_hit": False,
                "scooper_touch_pizza": False,
            })
            min_time = time_s - WINDOW_SECONDS
            recent_events = [e for e in recent_events if e["time_s"] >= min_time]

            # primary_in_roi stays False in this frame
            prev_primary_in_roi = False

            if idx % 50 == 0:
                print(f"Processed {idx}/{len(frame_files)} frames...")
            continue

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

        # 🔑 Detect ROI enter event (False -> True)
        if primary_in_roi and not prev_primary_in_roi:
            # New ROI visit started → allow a violation again
            can_trigger_violation = True
            # Reset window to only consider events in this ROI cycle
            recent_events = []

        # --- C) any scooper touching pizza (global) this frame? ---
        scooper_touch_pizza_this_frame = False
        for (sx, sy, sbbox) in scooper_dets:
            for (px1, py1, px2, py2) in pizza_bboxes:
                if px1 <= sx <= px2 and py1 <= sy <= py2:
                    scooper_touch_pizza_this_frame = True
                    break
            if scooper_touch_pizza_this_frame:
                break

        # Store this frame's summary in the 2s history
        recent_events.append({
            "frame_id": frame_id,
            "time_s": time_s,
            "roi_hit": primary_in_roi,              # only nearest hand considered
            "scooper_touch_pizza": scooper_touch_pizza_this_frame,
        })

        # Remove events outside time window
        min_time = time_s - WINDOW_SECONDS
        recent_events = [e for e in recent_events if e["time_s"] >= min_time]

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

        # Is primary hand one of the hands on pizza?
        primary_touching_pizza = False
        for (px1, py1, px2, py2) in pizza_bboxes:
            if px1 <= primary_cx <= px2 and py1 <= primary_cy <= py2:
                primary_touching_pizza = True
                break

        # === VIOLATION CONDITION ===
        #
        # 1) We are allowed to trigger (hand has visited ROI since last violation)
        # 2) At least TWO hands touching pizza in this frame
        # 3) Primary hand is one of them
        # 4) In last 2s: primary hand had ROI hits AND no scooper->pizza
        #
        if can_trigger_violation and num_hands_on_pizza >= 2 and primary_touching_pizza:
            if frame_id - last_violation_frame >= MIN_FRAMES_BETWEEN_VIOLATIONS:
                any_recent_roi_hit = any(e["roi_hit"] for e in recent_events)
                any_recent_scooper_pizza = any(e["scooper_touch_pizza"] for e in recent_events)

                if any_recent_roi_hit and not any_recent_scooper_pizza:
                    # === VIOLATION ===
                    last_violation_frame = frame_id
                    can_trigger_violation = False   # 🔑 block further violations until next ROI enter

                    violation_info = {
                        "video_id": VIDEO_ID,
                        "frame_id": frame_id,
                        "timestamp": time_s,
                        "num_hands_on_pizza": num_hands_on_pizza,
                    }
                    violations.append(violation_info)

                    # Save annotated image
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
                        "VIOLATION (cycle complete)",
                        (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

                    out_path = os.path.join(OUT_DIR, f"{frame_id:06d}_violation.jpg")
                    cv2.imwrite(out_path, img_copy)
                    violation_info["image_path"] = out_path

                    print(
                        f"[VIOLATION] Frame {frame_id} t={time_s:.2f}s, "
                        f"hands_on_pizza={num_hands_on_pizza}, img={out_path}"
                    )

        # update previous ROI state for next frame
        prev_primary_in_roi = primary_in_roi

        if idx % 50 == 0:
            print(f"Processed {idx}/{len(frame_files)} frames...")

    # Summary
    print("\n=== DONE (nearest-hand, ROI-cycle, 2s-window, 2-hands-on-pizza logic) ===")
    print(f"Total violations detected: {len(violations)}")
    for v in violations:
        print(
            f" - Frame {v['frame_id']} at t={v['timestamp']:.2f}s, "
            f"hands_on_pizza={v['num_hands_on_pizza']}, img={v.get('image_path','')}"
        )


if __name__ == "__main__":
    main()
