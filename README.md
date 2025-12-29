# Pizza Store Scooper Violation Detection (Microservices)

This project detects hygiene violations in a pizza store: **a hand enters the ingredient ROI and transfers ingredients to pizza without using the scooper** (time-window logic), and reports violations in real time.

## Architecture

Services communicate via **Kafka** topics:

- **Frame Reader** (producer) → publishes frame metadata to Kafka topic `frames.raw`
- **Detection Service** (consumer/producer) → runs YOLO detection + violation logic, saves annotated frames, publishes violation events to Kafka topic `violations`
- **Streaming Service** (consumer + REST/UI) → consumes `violations` and serves a UI + REST endpoints

Kafka Topics:

- `frames.raw`: frame messages (`video_id`, `frame_id`, `timestamp`, `frame_path`)
- `violations`: violation events (`video_id`, `frame_id`, `timestamp`, `image_path`, `bounding_boxes`)

## Requirements

- Windows 10/11
- Python 3.12
- Docker Desktop (Kafka only)
- GPU not required (CPU OK)

## Setup

### 1) Start Kafka (Docker)

From repo root:

```bash
docker compose -f docker-compose.kafka.yml up -d
docker ps
```

Kafka will be reachable from the host at:

- `127.0.0.1:19092`

### 2) Create Python environments (3 terminals)

Install deps for each service:

```bash
cd services/frame_reader
pip install -r requirements.txt

cd ../detection_service
pip install -r requirements.txt

cd ../streaming_service
pip install -r requirements.txt
```

## Run (Local services + Kafka in Docker)

> These commands assume **Windows CMD** (because of `set VAR=...`).  
> If you use **PowerShell**, replace with: `$env:VAR="..."`

### Terminal 1 — Detection Service

```bat
cd services/detection_service
set KAFKA_BOOTSTRAP=127.0.0.1:19092
set FRAMES_TOPIC=frames.raw
set VIOLATIONS_TOPIC=violations
python detection_kafka_service.py
```

### Terminal 2 — Streaming Service (UI + REST)

```bat
cd services/streaming_service
set KAFKA_BOOTSTRAP=127.0.0.1:19092
set VIOLATIONS_TOPIC=violations
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open UI:

- http://localhost:8000

### Terminal 3 — Frame Reader (Send a video)

**Recommended (repo-relative paths):**

```bat
cd services/frame_reader
set KAFKA_BOOTSTRAP=127.0.0.1:19092
set FRAMES_TOPIC=frames.raw
set VIDEO_ID=Sah_w_b3dha_ghalt
set VIDEO_PATH=..\..\dataideos\Sah_w_b3dha_ghalt.mp4
set FRAMES_ROOT=..\..\sharedrames
python producer_frames_kafka.py
```

**Example (absolute paths):**

```bat
set VIDEO_PATH=Y:\EagleVisionTask\pizza-scooper-monitor\data\videos\Sah_w_b3dha_ghalt.mp4
set FRAMES_ROOT=Y:\EagleVisionTask\pizza-scooper-monitor\shared\frames
```

## Output

Annotated violation frames are saved to:

- `shared/annotated/`

The UI shows:

- total violations per video
- list of violations (`frame_id` + `timestamp`)
- snapshots of violations

## Violation Logic (High Level)

- ROIs are defined in `config/rois/cam_1_rois.json` (4-point polygon).
- Track the hand nearest to ROI.
- If the hand enters ROI and the scooper does not move with the hand **and** the hand reaches pizza within **2 seconds** (and the “two-hands on pizza” condition is satisfied), count as a violation.
- **Dedupe:** do not count another violation until the hand returns to ROI again.

## Notes

Full dockerization of the heavy ML service may be unstable on low-disk-space Windows setups. Kafka is dockerized; Python services run locally for reliability.
