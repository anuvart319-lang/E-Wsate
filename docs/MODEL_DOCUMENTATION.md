# Model Documentation

## 1. Pretrained YOLO11n (`models/yolo11n.pt`)

- **Role:** Fast local detection of general consumer electronics (e.g., `cell phone`, `laptop`, `keyboard`, `mouse`, `tv`).
- **Provenance:** Official Ultralytics YOLO11n weights pretrained on COCO. **This model was not custom-trained in this repository.**
- **Device Selection:** Automatically selects `cuda`, Apple `mps`, or `cpu`, falling back to `cpu` if accelerator inference fails.

## 2. Roboflow E-Waste Model (`e-waste-dataset-r0ojc/43`)

- **Role:** Specialized e-waste object detection via Roboflow Serverless Inference (`https://serverless.roboflow.com`).
- **Provenance:** Hosted Roboflow model configured via `ROBOFLOW_MODEL_ID` and authenticated via `ROBOFLOW_API_KEY`.

## 3. Thresholds & Model Agreement

- **Confidence Thresholds:** Configurable in the sidebar and `.env` (`CONFIDENCE_THRESHOLD=0.20`, `YOLO_CONFIDENCE_THRESHOLD=0.15`).
- **Model Agreement:** When both YOLO11n and Roboflow detect the same compatible object with `IoU >= iou_threshold`, `model_agreement` is marked `True` and `verification_status` is set to `Verified by multiple models`.
- **Important Note:** Model agreement provides corroborating evidence, **not** guaranteed correctness, and original model confidence scores are never artificially boosted.

## 4. Evaluation & Dataset Requirements

This repository does not include a labeled benchmark evaluation dataset. Consequently, no precision, recall, or mAP metrics are claimed for the combined pipeline. Formal accuracy benchmarking requires a labeled held-out e-waste test set.
