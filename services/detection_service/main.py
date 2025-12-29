import os
import json
import cv2
import numpy as np
from ultralytics import YOLO

# =============== CONFIG =================
VIDEO_ID = "Sah_w_b3dha_ghalt"
FRAME_PATH = f"../../shared/frames/{VIDEO_ID}/000350.jpg"
MODEL_PATH = "./models/pizza_yolo12.pt"
ROIS_PATH = "../../config/rois/cam_1_rois.json"


def load_rois(rois_path):
    if not os.path.exists(rois_path):
        print(f"WARNING: ROI file not found at {rois_path}")
        return []

    with open(rois_path, "r") as f:
        rois = json.load(f)
    return rois




def draw_rois(img, rois):
    for roi in rois:

        if roi.get("type") == "polygon":
            pts = np.array([ (p["x"], p["y"]) for p in roi["points"] ])
            cv2.polylines(img, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

            # put text label
            x_mean = int(np.mean([p["x"] for p in roi["points"]]))
            y_mean = int(np.mean([p["y"] for p in roi["points"]]))
            cv2.putText(img, roi["roi_id"], 
                        (x_mean - 30, y_mean),
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.6, (255, 0, 0), 2)

        elif roi.get("type") == "rect":
            x1, y1, x2, y2 = roi["x1"], roi["y1"], roi["x2"], roi["y2"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)



def main():
    # 1) Check frame exists
    if not os.path.exists(FRAME_PATH):
        print(f"ERROR: Frame not found: {FRAME_PATH}")
        return

    # 2) Load image
    img = cv2.imread(FRAME_PATH)
    if img is None:
        print(f"ERROR: Cannot read image: {FRAME_PATH}")
        return

    h, w, _ = img.shape
    print(f"Loaded frame size: {w}x{h}")

    # 3) Load ROIs
    rois = load_rois(ROIS_PATH)
    print(f"Loaded {len(rois)} ROIs from {ROIS_PATH}")

    # 4) Load YOLO model
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        return

    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    # 5) Run inference
    print("Running inference...")
    results = model(img)[0]

    # 6) Draw detections
    print("Detections:")
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        label = model.names[cls_id] if model.names and cls_id in model.names else str(cls_id)
        print(f" - {label:8s} {conf:.2f}  bbox=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")

        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"{label} {conf:.2f}",
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

    # 7) Draw ROIs on top
    draw_rois(img, rois)

    # 8) Save annotated image
    out_dir = "../../shared/annotated"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{VIDEO_ID}_000350_with_roi.jpg")
    cv2.imwrite(out_path, img)
    print(f"Annotated frame with ROI saved to: {out_path}")


if __name__ == "__main__":
    main()
