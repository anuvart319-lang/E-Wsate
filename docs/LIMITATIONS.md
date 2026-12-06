# Limitations

- **No Custom Training Included:** YOLO11n uses pretrained COCO weights; specialized e-waste classes rely on the external Roboflow model (`e-waste-dataset-r0ojc/43`).
- **API Dependency:** Roboflow inference requires an active internet connection and a valid `ROBOFLOW_API_KEY`.
- **Small & Occluded Objects:** Very small components (e.g., loose resistors or heavily occluded PCBs) may be missed despite tiled scanning.
- **No Physical Condition Assessment:** Computer vision cannot determine internal battery swelling, electrical safety, or functional status.
- **Confidence Calibration:** Raw model confidence scores are not calibrated probabilities, and multi-model agreement does not guarantee ground-truth correctness.
- **No Benchmark Dataset:** This repository does not include a labeled evaluation dataset, so precision/recall/mAP metrics are not reported.
