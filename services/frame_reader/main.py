import cv2
import os

VIDEO_ID = "Sah_w_b3dha_ghalt"
VIDEO_PATH = "Y:\\EagleVisionTask\\pizza-scooper-monitor\\data\\videos\\Sah_w_b3dha_ghalt.mp4"
FRAMES_ROOT = "../../shared/frames"

def main():
    frames_dir = os.path.join(FRAMES_ROOT, VIDEO_ID)
    os.makedirs(frames_dir, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 25

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_filename = f"{frame_id:06d}.jpg"
        frame_path = os.path.join(frames_dir, frame_filename)

        cv2.imwrite(frame_path, frame)

        if frame_id % 50 == 0:
            print(f"Saved frame {frame_id} -> {frame_path}")

        frame_id += 1

    cap.release()
    print(f"Done. Total frames saved: {frame_id}")

if __name__ == "__main__":
    main()
