import os
import json
import numpy as np
import cv2


def load_rois(rois_path):
    """Load ROI definitions from JSON file."""
    if not os.path.exists(rois_path):
        print(f"WARNING: ROI file not found at {rois_path}")
        return []

    with open(rois_path, "r") as f:
        rois = json.load(f)
    return rois


def point_in_polygon(point, polygon_points):
    """
    Check if a point (x, y) is inside a polygon defined by list of dicts:
    [{"x":..,"y":..}, ...]
    """
    pts = np.array([(p["x"], p["y"]) for p in polygon_points], dtype=np.int32)
    x, y = float(point[0]), float(point[1])

    # cv2.pointPolygonTest returns:
    #   > 0  if inside
    #   = 0  if on edge
    #   < 0  if outside
    res = cv2.pointPolygonTest(pts, (x, y), False)
    return res >= 0  # consider edge as inside


def is_point_in_roi(point, roi):
    """Check if point (x, y) is inside given ROI (rect or polygon)."""
    if roi.get("type") == "polygon":
        return point_in_polygon(point, roi["points"])

    if roi.get("type") == "rect":
        x, y = point
        x1, y1, x2, y2 = roi["x1"], roi["y1"], roi["x2"], roi["y2"]
        return (x1 <= x <= x2) and (y1 <= y <= y2)

    return False


def draw_rois(img, rois):
    """Draw ROIs on the image for visualization."""
    for roi in rois:
        if roi.get("type") == "polygon":
            pts = np.array([(p["x"], p["y"]) for p in roi["points"]], dtype=np.int32)
            cv2.polylines(img, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

            x_mean = int(np.mean([p["x"] for p in roi["points"]]))
            y_mean = int(np.mean([p["y"] for p in roi["points"]]))
            cv2.putText(
                img,
                roi["roi_id"],
                (x_mean - 30, y_mean),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )

        elif roi.get("type") == "rect":
            x1, y1, x2, y2 = roi["x1"], roi["y1"], roi["x2"], roi["y2"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                img,
                roi["roi_id"],
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )
