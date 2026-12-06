# Model Weights Management

## Required Model Weights

- **File:** `yolo11n.pt` (5.4 MB)
- **Expected Location:** `models/yolo11n.pt`
- **Source:** Pretrained Ultralytics YOLO11n weights (COCO 80-class pretrained model, not custom-trained in this repository).
- **Licensing:** Ultralytics YOLO11 weights are distributed under the Ultralytics AGPL-3.0 / Enterprise license. Verify license compatibility for commercial deployments.

## Configuration

Set the model path in `.env`:

```env
YOLO_MODEL_PATH=models/yolo11n.pt
```

## If Weights Are Missing

1. If `models/yolo11n.pt` is absent, the application logs a clear error in the **Pipeline Health** sidebar panel instead of silently substituting a different model.
2. You can download the official YOLO11n weights via Ultralytics in Python (internet required):
   ```bash
   python3 -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
   mv yolo11n.pt models/yolo11n.pt
   ```
