import os
import cv2
from ultralytics import YOLO

from roi_utils import load_rois, draw_rois, is_point_in_roi

# ===== CONFIG =====
VIDEO_ID = "Sah_w_b3dha_ghalt"
FRAMES_DIR = f"../../shared/frames/{VIDEO_ID}"
MODEL_PATH = "./models/pizza_yolo12.pt"
ROIS_PATH = "../../config/rois/cam_1_rois.json"
OUT_DIR = f"../../shared/annotated/{VIDEO_ID}_roi_hits"


def main():
    # 1) Check frames directory
    if not os.path.exists(FRAMES_DIR):
        print(f"ERROR: Frames folder not found: {FRAMES_DIR}")
        return

    # 2) Load ROIs
    rois = load_rois(ROIS_PATH)
    if not rois:
        print("ERROR: No ROIs loaded. Check JSON file.")
        return

    # We assume only ROIs for cam_1 for now
    print(f"Loaded {len(rois)} ROIs")

    # 3) Load YOLO model
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        return

    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    # 4) Prepare output folder
    os.makedirs(OUT_DIR, exist_ok=True)

    # 5) Iterate all frames (sorted)
    frame_files = sorted(
        [f for f in os.listdir(FRAMES_DIR) if f.lower().endswith(".jpg")]
    )
    print(f"Found {len(frame_files)} frames in {FRAMES_DIR}")

    total_hits = 0

    for idx, fname in enumerate(frame_files):
        frame_path = os.path.join(FRAMES_DIR, fname)
        frame_id = int(os.path.splitext(fname)[0])  # "000350" -> 350

        img = cv2.imread(frame_path)
        if img is None:
            print(f"WARNING: Cannot read frame: {frame_path}")
            continue

        # YOLO inference
        results = model(img)[0]

        # Collect hand detections
        hands = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id] if model.names and cls_id in model.names else str(cls_id)
            if label.lower() != "hand":
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # center point of the hand bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            hands.append((cx, cy, (x1, y1, x2, y2)))

        # Check if any hand center is inside any ROI
        frame_has_roi_hit = False
        for (cx, cy, (x1, y1, x2, y2)) in hands:
            for roi in rois:
                if is_point_in_roi((cx, cy), roi):
                    frame_has_roi_hit = True
                    break
            if frame_has_roi_hit:
                break

        if frame_has_roi_hit:
            total_hits += 1
            print(f"[HIT] Frame {frame_id} has hand inside ROI.")

            # Draw detections + ROIs for visualization
            # Draw all hands with different color
            for (cx, cy, (x1, y1, x2, y2)) in hands:
                x1i, y1i, x2i, y2i = map(int, (x1, y1, x2, y2))
                cv2.rectangle(img, (x1i, y1i), (x2i, y2i), (0, 255, 0), 2)
                cv2.circle(img, (int(cx), int(cy)), 4, (0, 255, 0), -1)

            draw_rois(img, rois)

            out_path = os.path.join(OUT_DIR, f"{frame_id:06d}_hit.jpg")
            cv2.imwrite(out_path, img)

        # Optional: skip some frames for speed
        if idx % 50 == 0:
            print(f"Processed {idx}/{len(frame_files)} frames...")

    print(f"Done. Total frames with hand inside ROI: {total_hits}")


if __name__ == "__main__":
    main()
