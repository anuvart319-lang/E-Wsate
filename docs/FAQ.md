# Frequently Asked Questions (FAQ)

**Q: Can I run E-Waste Vision AI without a Roboflow API key?**
Yes. You can uncheck **Enable Roboflow Model** in the sidebar (or leave `ROBOFLOW_API_KEY` unset) to run local YOLO11n detection on general electronics.

**Q: Does the app store my uploaded images on disk?**
No, by default `RETAIN_UPLOADED_IMAGES=false`. Only structured detection metadata is saved in SQLite (`data/ewaste_history.db`).

**Q: Why does an item show "Needs manual verification"?**
Either the detected class could not be mapped to the 28 supported e-waste profiles (`Unknown / Unsupported`), or its confidence fell below `0.20`.

**Q: Does multi-model agreement mean a detection is 100% accurate?**
No. It means both YOLO11n and Roboflow produced overlapping predictions of a compatible class. Original confidence scores are preserved without artificial boosting.
