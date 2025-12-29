import os
import json
import cv2
from kafka import KafkaProducer

# =============== CONFIG =================
FRAMES_ROOT = os.getenv("FRAMES_ROOT", "Y:\\EagleVisionTask\\pizza-scooper-monitor\\shared\\frames")
VIDEO_PATH = os.getenv("VIDEO_PATH", "Y:\\EagleVisionTask\\pizza-scooper-monitor\\data\\videos\\Sah_w_b3dha_ghalt.mp4")
VIDEO_ID = os.getenv("VIDEO_ID", "Sah_w_b3dha_ghalt")

KAFKA_BOOTSTRAP = "127.0.0.1:19092"
FRAMES_TOPIC = os.getenv("FRAMES_TOPIC", "frames.raw")



def create_producer():
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda v: v.encode("utf-8") if v is not None else None,
    )
    return producer


def main():
    # 1) Prepare frames folder on shared disk
    frames_dir = os.path.join(FRAMES_ROOT, VIDEO_ID)
    os.makedirs(frames_dir, exist_ok=True)

    # 2) Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    print(f"Using FPS = {fps}")

    # 3) Kafka producer
    producer = create_producer()
    print(f"Connected to Kafka at {KAFKA_BOOTSTRAP}, topic='{FRAMES_TOPIC}'")

    frame_id = 0
    sent_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save frame to shared folder
        frame_filename = f"{frame_id:06d}.jpg"
        frame_path_rel = os.path.join(FRAMES_ROOT, VIDEO_ID, frame_filename)
        frame_path_abs = os.path.abspath(frame_path_rel)

        cv2.imwrite(frame_path_abs, frame)

        # Compute timestamp in seconds
        time_s = frame_id / fps

        # 4) Build Kafka message payload
        payload = {
            "video_id": VIDEO_ID,
            "frame_id": frame_id,
            "time_s": time_s,
            "frame_path": frame_path_abs,
        }

        # 🔑 IMPORTANT: send key as STRING, let key_serializer encode it
        producer.send(
            FRAMES_TOPIC,
            key=VIDEO_ID,      # <-- changed (no .encode here)
            value=payload,
        )
        sent_count += 1

        if frame_id % 50 == 0:
            print(f"Sent frame {frame_id} to Kafka, path={frame_path_abs}")

        frame_id += 1

    cap.release()
    producer.flush()
    print(f"Done. Total frames sent to Kafka: {sent_count}")


if __name__ == "__main__":
    main()
