import threading
import json
import os
from typing import Dict, Any, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from kafka import KafkaConsumer

# ================= CONFIG =================
KAFKA_BOOTSTRAP = "127.0.0.1:19092"
VIOLATIONS_TOPIC = os.getenv("VIOLATIONS_TOPIC", "violations")


# (not mandatory for serving images, but kept for reference)
ANNOTATED_ROOT = "../../shared/annotated"

app = FastAPI(
    title="Pizza Scooper Streaming Service",
    description="Exposes violations summary and images via REST API",
    version="1.1.0",
)

# Serve static frontend at /static and index.html at /
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def root():
    here = os.path.dirname(__file__)
    index_path = os.path.join(here, "static", "index.html")
    return FileResponse(index_path)


# ================= IN-MEMORY STATE =================
# video_stats[video_id] = {
#   "violations_count": int,
#   "last_violation": {"frame_id": int, "timestamp": float, "image_path": str} | None,
#   "violations": [ {"frame_id": int, "timestamp": float, "image_path": str}, ... ],
#   "_seen_frames": set(int)   # internal dedupe
# }
video_stats: Dict[str, Dict[str, Any]] = {}


# =============== KAFKA BACKGROUND CONSUMER ===============

def start_violations_consumer():
    print(f"[STREAMING] Starting Kafka consumer on topic '{VIOLATIONS_TOPIC}'...")
    consumer = KafkaConsumer(
        VIOLATIONS_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        key_deserializer=lambda v: v.decode("utf-8") if v is not None else None,
        auto_offset_reset="earliest",
        group_id="streaming-service",   # if you ever need to replay: change to streaming-service-v2
        enable_auto_commit=True,
    )

    for msg in consumer:
        video_id = msg.key if isinstance(msg.key, str) else (
            msg.key.decode("utf-8") if msg.key else "unknown"
        )
        data = msg.value

        frame_id = data.get("frame_id")
        timestamp = data.get("timestamp")
        image_path = data.get("image_path")
        count_for_video = data.get("violations_count_for_video", 0)

        if frame_id is None:
            continue

        if video_id not in video_stats:
            video_stats[video_id] = {
                "violations_count": 0,
                "last_violation": None,
                "violations": [],
                "_seen_frames": set(),
            }

        stats = video_stats[video_id]

        # Update the count (sender is the detection service)
        stats["violations_count"] = int(count_for_video)

        v = {
            "frame_id": int(frame_id),
            "timestamp": float(timestamp) if timestamp is not None else None,
            "image_path": image_path,
        }

        # Dedupe to avoid duplicates if Kafka replays
        if v["frame_id"] not in stats["_seen_frames"]:
            stats["_seen_frames"].add(v["frame_id"])
            stats["violations"].append(v)

        # Always set last_violation to the most recent received message
        stats["last_violation"] = v

        ts_str = f"{v['timestamp']:.2f}" if isinstance(v["timestamp"], float) else str(v["timestamp"])
        print(
            f"[STREAMING] Updated stats for video={video_id} -> "
            f"violations={stats['violations_count']}, frame={v['frame_id']}, t={ts_str}s"
        )


def run_consumer_in_background():
    t = threading.Thread(target=start_violations_consumer, daemon=True)
    t.start()


@app.on_event("startup")
def on_startup():
    run_consumer_in_background()
    print("[STREAMING] FastAPI app started, Kafka consumer running in background.")


# =============== REST ENDPOINTS ===============

@app.get("/api/videos", summary="List all videos with violation counts")
def list_videos():
    result = []
    for vid, stats in video_stats.items():
        result.append({
            "video_id": vid,
            "violations_count": stats.get("violations_count", 0),
        })
    return {"videos": result}


@app.get("/api/videos/{video_id}/summary", summary="Summary for a given video")
def video_summary(video_id: str):
    if video_id not in video_stats:
        raise HTTPException(status_code=404, detail="Video not found in stats yet.")

    stats = video_stats[video_id]
    return {
        "video_id": video_id,
        "violations_count": stats.get("violations_count", 0),
        "last_violation": stats.get("last_violation"),
    }


@app.get("/api/videos/{video_id}/violations", summary="All violations for a given video")
def list_violations(video_id: str):
    if video_id not in video_stats:
        raise HTTPException(status_code=404, detail="Video not found in stats yet.")

    stats = video_stats[video_id]
    violations: List[Dict[str, Any]] = stats.get("violations", [])

    # newest first
    violations_sorted = sorted(violations, key=lambda x: x["frame_id"], reverse=True)
    return {"video_id": video_id, "violations": violations_sorted}


@app.get("/api/videos/{video_id}/violation_image/{frame_id}", summary="Violation image by frame_id")
def violation_image_by_frame(video_id: str, frame_id: int):
    if video_id not in video_stats:
        raise HTTPException(status_code=404, detail="Video not found in stats yet.")

    stats = video_stats[video_id]
    for v in stats.get("violations", []):
        if int(v.get("frame_id", -1)) == int(frame_id):
            image_path = v.get("image_path")
            if not image_path or not os.path.exists(image_path):
                raise HTTPException(status_code=404, detail="Violation image file not found on disk.")
            return FileResponse(image_path, media_type="image/jpeg")

    raise HTTPException(status_code=404, detail="Violation not found.")


@app.get("/api/videos/{video_id}/last_violation_image", summary="Last violation image")
def last_violation_image(video_id: str):
    if video_id not in video_stats:
        raise HTTPException(status_code=404, detail="Video not found in stats yet.")

    last_v = video_stats[video_id].get("last_violation")
    if not last_v or not last_v.get("image_path"):
        raise HTTPException(status_code=404, detail="No violation image for this video.")

    image_path = last_v["image_path"]
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="Violation image file not found on disk.")

    return FileResponse(image_path, media_type="image/jpeg")
