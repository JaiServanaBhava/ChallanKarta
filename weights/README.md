# ChallanKarta Model Weights

Place your custom-trained YOLO weights here:
- `helmet_best.pt` — Specialized helmetless rider / triple riding / phone / wrong-side detector
- `plate_best.pt` — Specialized Indian license plate bounding-box detector

If these weights are absent or fail to load:
1. If `INFERENCE_API_URL` is configured, `backend/ai_engine.py` automatically forwards inference to the remote Colab/Render FastAPI `/analyze` endpoint.
2. Otherwise, it gracefully falls back to `DEMO MODE` using `yolo11n.pt` (COCO classes + scene-graph rules engine) or OpenCV vision heuristics.
